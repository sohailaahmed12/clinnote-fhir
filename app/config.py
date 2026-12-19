import os
from dotenv import load_dotenv

load_dotenv()

ENGINE = os.getenv("ENGINE", "mock")
MODEL_NAME = os.getenv("MODEL_NAME", "")
QUANTIZATION = os.getenv("QUANTIZATION", "awq")
MAX_BATCH = int(os.getenv("MAX_BATCH", "32"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
