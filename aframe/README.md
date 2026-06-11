python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

python3 generate_data.py

python3 cnn_model.py

python3 train.py