import pandas as pd
import numpy as np
import os

def create_dummy_fer(path="data/fer2013.csv"):
    if not os.path.exists("data"):
        os.makedirs("data")
        
    print(f"Creating dummy FER2013 at {path}...")
    
    data = []
    # Create 20 samples
    for i in range(20):
        # 7 emotions (0-6)
        label = i % 7
        # 48x48 = 2304 pixels
        pixels = np.random.randint(0, 255, 2304).astype(str)
        pixels_str = " ".join(pixels)
        
        usage = "Training" if i < 16 else "PublicTest"
        
        data.append({"emotion": label, "pixels": pixels_str, "Usage": usage})
        
    df = pd.DataFrame(data)
    df.to_csv(path, index=False)
    print("Dummy FER2013 created.")

if __name__ == "__main__":
    create_dummy_fer()
