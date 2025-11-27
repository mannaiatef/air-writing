# Air-Writing Recognition & Virtual Board Writer ✍️

A real-time AI application that lets you write letters in the air using your finger. The system automatically recognizes written characters and displays them on a virtual whiteboard.

## 🚀 Features

- **Real-time Hand Tracking**: Uses MediaPipe to track your index finger
- **Air-Writing Detection**: Captures finger trajectories as strokes
- **Character Recognition**: CNN model trained on EMNIST dataset (A-Z, 0-9)
- **Virtual Whiteboard**: Clean GUI showing live camera and virtual board
- **Gesture Controls**:
  - ☝️ **Index Finger Up** - Writing mode
  - ✌️ **Two Fingers** - Add space
  - 👍 **Thumb Up** - New line
  - ✊ **Fist** - Clear board

## 📋 Requirements

- Python 3.10+
- Webcam
- Dependencies listed in `requirements.txt`

## 🛠️ Installation

1. **Navigate to project directory**:
   ```bash
   cd air-writing
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate initial model** (creates dummy weights):
   ```bash
   python backend/recognition_model/create_dummy.py
   ```

## 🎮 Usage

### Quick Start

Run the Flask application:
```bash
python backend/app.py
```

Then open your browser and navigate to:
```
http://localhost:5000
```

### Training the Model (Optional but Recommended)

For accurate character recognition, train the model:

1. Install Jupyter:
   ```bash
   pip install jupyter tensorflow-datasets
   ```

2. Run the training notebook:
   ```bash
   jupyter notebook backend/recognition_model/train.ipynb
   ```

3. Follow the notebook cells to train on EMNIST dataset
4. The trained model will be saved as `weights.h5`

## 📂 Project Structure

```
air-writing/
 ├── backend/
 │    ├── app.py                      # Flask server
 │    ├── recognition_model/
 │    │     ├── model.py              # CNN architecture
 │    │     ├── create_dummy.py       # Generate placeholder weights
 │    │     └── train.ipynb           # Training notebook
 │    └── utils/
 │          ├── hand_tracking.py      # MediaPipe hand tracking
 │          └── board_writer.py       # Virtual board logic
 ├── frontend/
 │    ├── index.html                  # Web interface
 │    └── style.css                   # Styling
 ├── requirements.txt
 └── README.md
```

## 🎯 How It Works

1. **Hand Detection**: MediaPipe detects hand landmarks in real-time
2. **Gesture Recognition**: Identifies writing mode (index finger up)
3. **Stroke Capture**: Records finger trajectory while writing
4. **Segmentation**: After 0.8s of no movement, segments the stroke
5. **Preprocessing**: Converts stroke to 28×28 grayscale image
6. **Recognition**: CNN predicts the character
7. **Display**: Shows result on virtual board

## 🎨 UI Features

- Split-screen layout (camera + board)
- Modern gradient design with glassmorphism
- Real-time gesture feedback
- Responsive layout

## 📝 Notes

- Ensure good lighting for optimal hand detection
- Keep hand movements clear and deliberate
- The dummy model will give random predictions until properly trained
- Training on EMNIST takes ~5-10 minutes on a modern CPU

## 🔧 Troubleshooting

- **Camera not working**: Check camera permissions and try different camera indices
- **Model errors**: Run `create_dummy.py` to regenerate weights
- **Poor recognition**: Train the model using the provided notebook

## 📄 License

MIT License
