import pickle
from dummy_model import DummyModel

if __name__ == "__main__":
    model = DummyModel()
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Wrote model.pkl (DummyModel)")
