from load_data import load_data
from preprocessing import transform
from prepare_ml import prepare_ml
from ml import train

if __name__ == "__main__":
    load_data()
    transform()
    prepare_ml()
    train()