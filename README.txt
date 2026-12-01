PHISHING EMAIL DETECTION - QUICK START

1. Install Python 3.
2. Open this project folder in PowerShell / Terminal.
3. Install libraries:
   python -m pip install -r requirements.txt

4. Train the model:
   python train_model.py

5. Test an email:
   python predict.py

Files:
- emails.csv: small sample training dataset
- train_model.py: feature extraction, training, evaluation and confusion matrix
- predict.py: predicts Phishing or Safe for typed email text
- requirements.txt: required Python libraries

IMPORTANT:
The included dataset is a SMALL DEMONSTRATION DATASET created for a quick prototype.
Its accuracy is not a reliable measure of real-world performance. For a proper project,
replace/add a larger, labelled, legally obtained email dataset, remove duplicates,
and evaluate on a separate unseen test set. A "Safe" prediction does not guarantee
that an email is genuine. Do not open suspicious links or attachments to test them.
