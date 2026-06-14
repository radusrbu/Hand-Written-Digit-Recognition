import tkinter as tk
from tkinter import Canvas, Label, Button, Frame
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf
from tensorflow import keras
import io
import matplotlib.pyplot as plt

class DigitDrawer:
    def __init__(self, root):
        self.root = root
        self.root.title("Interactive Digit Recognition")
        self.root.geometry("600x500")
        
        
        try:
            self.model = keras.models.load_model('digit_recognition_model.h5')
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Please run nnprj.py first to train and save the model.")
            self.model = None
        
        
        self.canvas_size = 280  
        self.canvas = Canvas(root, width=self.canvas_size, height=self.canvas_size, 
                            bg='black', cursor='pencil')
        self.canvas.pack(pady=10)
        
      
        self.canvas.bind('<B1-Motion>', self.draw)
        self.canvas.bind('<Button-1>', self.draw)
        self.canvas.bind('<ButtonRelease-1>', self.predict)
        
     
        self.prediction_label = Label(root, text="Draw a digit (0-9)", 
                                     font=('Arial', 24, 'bold'), fg='blue')
        self.prediction_label.pack(pady=10)
        

        self.confidence_label = Label(root, text="", font=('Arial', 14))
        self.confidence_label.pack()
        
   
        button_frame = Frame(root)
        button_frame.pack(pady=10)
        
        clear_btn = Button(button_frame, text="Clear", command=self.clear_canvas, 
                          font=('Arial', 12), width=10, bg='lightgray')
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        predict_btn = Button(button_frame, text="Predict", command=self.predict, 
                            font=('Arial', 12), width=10, bg='lightgreen')
        predict_btn.pack(side=tk.LEFT, padx=5)
        
        preview_btn = Button(button_frame, text="Preview 28x28", command=self.show_preview, 
                            font=('Arial', 12), width=12, bg='lightblue')
        preview_btn.pack(side=tk.LEFT, padx=5)
        
      
        self.last_x = None
        self.last_y = None
        self.line_width = 15
        

        self.drawing_buffer = np.zeros((self.canvas_size, self.canvas_size), dtype=np.uint8)
        self.buffer_img = Image.new('L', (self.canvas_size, self.canvas_size), 0)
        self.buffer_draw = ImageDraw.Draw(self.buffer_img)
        
    def draw(self, event):
        """Draw on the canvas"""
        x, y = event.x, event.y
        
        if self.last_x and self.last_y:
            
            self.canvas.create_line(self.last_x, self.last_y, x, y, 
                                   width=self.line_width, fill='white', 
                                   capstyle=tk.ROUND, smooth=tk.TRUE)
            
           
            self.buffer_draw.line([(self.last_x, self.last_y), (x, y)], 
                                 fill=255, width=self.line_width)
        
        self.last_x = x
        self.last_y = y
        
      
        if not hasattr(self, '_predict_scheduled'):
            self._predict_scheduled = True
            self.root.after(300, self._delayed_predict)
    
    def _delayed_predict(self):
        """Delayed prediction to avoid too many calls"""
        self._predict_scheduled = False
        self.predict()
    
    def clear_canvas(self):
        """Clear the drawing canvas"""
        self.canvas.delete("all")
        self.last_x = None
        self.last_y = None
        self.drawing_buffer.fill(0)
        self.buffer_img = Image.new('L', (self.canvas_size, self.canvas_size), 0)
        self.buffer_draw = ImageDraw.Draw(self.buffer_img)
        self.prediction_label.config(text="Draw a digit (0-9)", fg='blue')
        self.confidence_label.config(text="")
    
    def get_canvas_image(self):
        """Convert canvas to PIL Image using the buffer, matching MNIST preprocessing"""
     
        img_array = np.array(self.buffer_img)
        
   
        rows = np.any(img_array, axis=1)
        cols = np.any(img_array, axis=0)
        
        if not rows.any() or not cols.any():
 
            return Image.new('L', (28, 28), 0)
        

        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]
        

        padding = 10
        y_min = max(0, y_min - padding)
        y_max = min(self.canvas_size, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(self.canvas_size, x_max + padding)
        
  
        digit_region = img_array[y_min:y_max+1, x_min:x_max+1]
        

        digit_img = Image.fromarray(digit_region, mode='L')
        
   
        target_size = 20
        w, h = digit_img.size
        
    
        if w > h:
            new_w = target_size
            new_h = int(h * (target_size / w))
        else:
            new_h = target_size
            new_w = int(w * (target_size / h))
      
        digit_img = digit_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
      
        final_img = Image.new('L', (28, 28), 0)
        
      
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        final_img.paste(digit_img, (paste_x, paste_y))
        
        return final_img
    
    def predict(self, event=None):
        """Predict the digit from the canvas drawing"""
        if self.model is None:
            self.prediction_label.config(text="Model not loaded!", fg='red')
            return
        
        try:
            
            img = self.get_canvas_image()
            
          
            img_array = np.array(img) / 255.0
            
      
            img_array = img_array.reshape(1, 28, 28, 1)
            

            prediction = self.model.predict(img_array, verbose=0)
            predicted_digit = np.argmax(prediction[0])
            confidence = prediction[0][predicted_digit] * 100
            
        
            self.prediction_label.config(text=f"Predicted: {predicted_digit}", 
                                        fg='green' if confidence > 50 else 'orange')
            self.confidence_label.config(text=f"Confidence: {confidence:.1f}%")
            
        except Exception as e:
            print(f"Prediction error: {e}")
            self.prediction_label.config(text="Error predicting", fg='red')
    
    def show_preview(self):
        """Show a preview of the processed 28x28 image"""
        try:
            img = self.get_canvas_image()
            # Display the 28x28 image
            plt.figure(figsize=(4, 4))
            plt.imshow(np.array(img), cmap='gray')
            plt.title('Processed 28x28 Image (as seen by model)')
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"Preview error: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitDrawer(root)
    root.mainloop()
