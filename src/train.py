from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

def train_model_RandomForest(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight='balanced',
        max_depth=12,             # Reduced from 20 to prevent memorization
        min_samples_leaf=5,       # Increased to ensure general patterns
        max_features='sqrt',    # Use sqrt of features for better generalization
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    # train_score = model.score(X_train, y_train)
    # test_score = model.score(X_test, y_test)

    # print(f"Training Accuracy RANDOM FOREST: {train_score:.4f}")
    # print(f"Test Accuracy RANDOM FOREST: {test_score:.4f}")

    return y_pred, y_test
