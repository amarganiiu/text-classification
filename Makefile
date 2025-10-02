PYTHON := python3

.PHONY: data train predict api test verify clean

data:
	$(PYTHON) src/data.py

train:
	$(PYTHON) src/train.py

predict:
	$(PYTHON) src/predict.py "The goalie blocked the puck in overtime"

api:
	uvicorn src.app:app --reload --port 8000

test:
	$(PYTHON) -m pytest -q

verify: data train test
	@echo "✅ Pipeline verified: data, train, tests passed."

clean:
	rm -f models/*.joblib
	rm -f reports/*.png reports/*.json reports/*.txt
