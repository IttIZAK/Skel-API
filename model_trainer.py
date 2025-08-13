import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

class PoseModelTrainer:
    def __init__(self):
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5)
        }
        self.best_model = None
        self.scaler = StandardScaler()
        self.data = None
        
    def load_data(self, filename):
        """Load data from CSV file"""
        if not os.path.isfile(filename):
            print(f"File not found: {filename}")
            return False
        
        self.data = pd.read_csv(filename)
        print(f"Loaded {len(self.data)} rows")
        print("Pose counts:")
        print(self.data['pose'].value_counts())
        return True
        
    def prepare_data(self):
        """Prepare data for training"""
        if self.data is None:
            print("No data loaded. Please load data first.")
            return False
        
        X = self.data.drop('pose', axis=1)
        y = self.data['pose']
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {len(self.X_train)} samples")
        print(f"Test set size: {len(self.X_test)} samples")
        return True
        
    def train_models(self):
        """Train multiple models and compare performance"""
        if self.data is None:
            print("No data available for training.")
            return None
        
        results = {}
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
            model.fit(self.X_train, self.y_train)
            
            train_score = model.score(self.X_train, self.y_train)
            test_score = model.score(self.X_test, self.y_test)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'train_acc': train_score,
                'test_acc': test_score
            }
            
            print(f"CV Score: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
            print(f"Training Accuracy: {train_score:.3f}")
            print(f"Test Accuracy: {test_score:.3f}")
        
        best_name = max(results, key=lambda k: results[k]['test_acc'])
        self.best_model = results[best_name]['model']
        
        print(f"\nBest model: {best_name}")
        print(f"Test Accuracy: {results[best_name]['test_acc']:.3f}")
        return results
    
    def evaluate_best_model(self):
        """Evaluate the best model with classification report and confusion matrix"""
        if self.best_model is None:
            print("No trained model available for evaluation.")
            return
        
        y_pred = self.best_model.predict(self.X_test)
        
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d',
                    xticklabels=self.best_model.classes_,
                    yticklabels=self.best_model.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
        
    def save_model(self, model_filename='pose_model.pkl', scaler_filename='pose_scaler.pkl'):
        """Save trained model and scaler to files"""
        if self.best_model is None:
            print("No model to save.")
            return
        
        joblib.dump(self.best_model, model_filename)
        joblib.dump(self.scaler, scaler_filename)
        print(f"Model saved to {model_filename}")
        print(f"Scaler saved to {scaler_filename}")

if __name__ == "__main__":
    data_path = r"C:\Project\Model-Skeletion-Dectection\NewModel\output\pose_data.csv"
    
    trainer = PoseModelTrainer()
    
    if trainer.load_data(data_path):
        if trainer.prepare_data():
            results = trainer.train_models()
            if results is not None:
                trainer.evaluate_best_model()
                trainer.save_model()
    else:
        print("Data loading failed. Please check the file path and try again.")
