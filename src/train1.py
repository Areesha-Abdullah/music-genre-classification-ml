from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler

def train_model_XGBoost(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model =XGBClassifier(
       n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
        eval_metric='mlogloss'
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    # train_score = model.score(X_train, y_train)
    # test_score = model.score(X_test, y_test)

    # print(f"Training Accuracy XGBOOST: {train_score:.4f}")
    # print(f"Test Accuracy XGBOOST: {test_score:.4f}")

    return y_pred, y_test
