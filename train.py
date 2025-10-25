import os
import numpy as np
from PIL import Image 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import sys 


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'PlantVillage') 

IMAGE_SIZE = (64, 64) 


print(f"--- Loading images from '{DATA_DIR}' ---")

X_data = [] 
y_data = []

try:
    print(f"\n--- DEBUGGING INFO ---")
    print(f"Script is running from: {SCRIPT_DIR}")
    print(f"Checking for 'PlantVillage' folder at: {DATA_DIR}")
    
    print(f"Files/folders found in script directory:")
    all_files_in_script_dir = os.listdir(SCRIPT_DIR)
    print(all_files_in_script_dir)
    
    if 'PlantVillage' not in all_files_in_script_dir:
        print("\n--- ERROR: 'PlantVillage' folder not found! ---")
        print("Python cannot see the 'PlantVillage' folder in the list above.")
        print("Please check for typos. Is it named 'plantvillage' (lowercase)?")
        exit()
    
    print(f"'PlantVillage' folder was found.")
    print(f"--- END DEBUGGING INFO ---\n")
  
    class_labels = os.listdir(DATA_DIR)
    
    if len(class_labels) < 2:
        print(f"--- ERROR ---")
        print(f"Found only {len(class_labels)} class folder in '{DATA_DIR}'.")
        print("You must have at least two class folders (e.g., 'sick' and 'healthy') to train a model.")
        exit()

    print(f"Found class folders: {class_labels}")

    for label in class_labels:
        class_path = os.path.join(DATA_DIR, label)
        
        if not os.path.isdir(class_path):
            continue
            
        print(f"Processing images for class: '{label}'")
        
        for image_file in os.listdir(class_path):
            image_path = os.path.join(class_path, image_file)
            
            try:
                img = Image.open(image_path)
                
                img_resized = img.resize(IMAGE_SIZE)
           
                img_gray = img_resized.convert('L')
               
                image_array = np.array(img_gray).flatten()
             
                X_data.append(image_array)
              
                y_data.append(label)

            except Exception as e:
           
                print(f"Warning: Could not read {image_path}. Skipping. Error: {e}")

except FileNotFoundError:
    print(f"--- ERROR ---")
    print(f"Data directory not found at '{DATA_DIR}'.")
    print("Please make sure your 'PlantVillage' folder is in the same directory as this script.")
    exit()

if not X_data:
    print("--- ERROR ---")
    print("No images were loaded. Check your folder structure and file types (.jpg, .png, etc.).")
    exit()

print("\n--- Image loading complete ---")

X = np.array(X_data)
y = np.array(y_data)

print(f"Total images loaded: {len(X)}")
print(f"Total labels loaded: {len(y)}")
print(f"Shape of image data (X): {X.shape}") 
print(f"Shape of label data (y): {y.shape}")   
print("\n")


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"We have {len(X_train)} images for training.")
print(f"We have {len(X_test)} images for testing.")
print("\n")
model = KNeighborsClassifier(n_neighbors=5) 

print("--- Model Training ---")
print("The model is 'studying' the image data... (this might take a moment)")
model.fit(X_train, y_train)
print("Model training complete!")
print("\n")

print("--- Model Testing ---")
print("Model is making predictions on new test images...")
predictions = model.predict(X_test)
print("Testing complete.")
print("\n")

accuracy = accuracy_score(y_test, predictions)

print("--- FINAL RESULTS ---")
print(f"Model's Test Score (Accuracy): {accuracy * 100:.2f}%")
print(f"This means the model guessed the correct plant status {accuracy * 100:.2f}% of the time.")

print("\n--- Example Predictions ---")
print(f"First 10 Predictions: {predictions[:10]}")
print(f"First 10 Real Answers:  {y_test[:10]}")
