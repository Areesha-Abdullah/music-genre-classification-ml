from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score    

def evaluate_model(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    print("Accuracy_score: ", accuracy)
    print("Precision_score: ", precision)
    print("Recall_score: ", recall)
    print("F1 Score: ", f1)
   
    print("\n")
    print("Classification Report:\n", classification_report(y_test, y_pred))