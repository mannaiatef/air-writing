import os
from model import create_model

def main():
    path = "backend/recognition_model/weights.h5"
    if not os.path.exists(path):
        print("Generating dummy model weights for initial run...")
        model = create_model()
        # Save without training just to have the file structure
        model.save(path)
        print(f"Saved dummy model to {path}")
    else:
        print(f"Model {path} already exists.")

if __name__ == "__main__":
    main()
