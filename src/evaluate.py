
import pickle, logging, os
from pathlib import Path
from sklearn.metrics import mean_squared_error
from data_ingestion import load_data
from preprocessing import preprocess_data

logs_dir = Path("logs")
logs_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=str(logs_dir / "eval.log"), level=logging.INFO)

model = pickle.load(open("model.pkl", "rb"))
df = load_data("data/data.csv")
X, y = preprocess_data(df)

pred = model.predict(X)
mse = mean_squared_error(y, pred)
logging.info(f"MSE: {mse}")
print(mse)
