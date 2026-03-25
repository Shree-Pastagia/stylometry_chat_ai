import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

class AuthorshipClassifier:
    def __init__(self, model_type='rf'):
        """
        model_type: 'rf' for Random Forest, 'lr' for Logistic Regression
        """
        self.model_type = model_type
        if model_type == 'lr':
            self.model = LogisticRegression(max_iter=1000)
        else:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            
    def prepare_data(self, df):
        """
        Prepares X and y data from the features dataframe.
        """
        X = df.drop(columns=['Author', 'Message'], errors='ignore')
        y = df['Author'] if 'Author' in df.columns else None
        return X, y
        
    def train_and_evaluate(self, df):
        """
        Trains the selected model and evaluates its accuracy on a test split.
        Returns accuracy, confusion matrix, and the classes.
        """
        X, y = self.prepare_data(df)
        
        # Requires at least a few samples to split
        if len(df) < 5:
            # If dataset is too small, just train on everything and test on everything
            X_train, X_test, y_train, y_test = X, X, y, y
        else:
            # Simple train-test split
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        
        # Predictions
        y_pred = self.model.predict(X_test)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=self.model.classes_)
        
        return acc, cm, self.model.classes_
        
    def predict(self, features_df):
        """
        Predicts the author given a dataframe of extracted features.
        """
        X, _ = self.prepare_data(features_df)
        return self.model.predict(X)
        
    def save_model(self, path="models/saved_model.pkl"):
        """
        Saves the trained model to disk.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.model, path)
        
    def load_model(self, path="models/saved_model.pkl"):
        """
        Loads a trained model from disk.
        """
        self.model = joblib.load(path)
