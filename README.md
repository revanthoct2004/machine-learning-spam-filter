1Create a file named requirements.txt in your project directory and paste the following lines into it:

pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
nltk
Open your terminal or command prompt and install these libraries using pip:

pip install -r requirements.txt
2. Run the Script
Save the Python code you provided as a file (e.g., spam_classifier.py).

Run the script from your terminal:


python spam_classifier.py
3. What Happens When You Run It
The script will execute the entire pipeline automatically:

Downloads Data: It will first check for sms.tsv. If it's not there, it will download it.

Trains Models: It will preprocess the data and then train both the Naive Bayes and Logistic Regression models.

Prints Evaluations: You will see the full evaluation metrics (accuracy, precision, etc.) printed to the console for both models.

Shows Plots: Two windows will pop up showing the confusion matrices, one for each model. You can close these to continue.

Saves Best Model: The script will announce which model was best (based on F1-score) and save it as best_spam_model.joblib.

Runs Examples: It will show predictions for a few built-in example messages.



Enter custom messages to classify (type 'exit' to quit):
Message>
Type any message, press Enter, and the loaded model will instantly classify it as SPAM or HAM. Type exit to quit.
