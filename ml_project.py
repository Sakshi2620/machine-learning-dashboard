import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

st.title("🧠 ML Interface Project")

# Step 1: Upload dataset
st.header("1️⃣ Upload Dataset")
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    # Step 2: Select Features
    st.header("2️⃣ Select Features")
    columns = df.columns.tolist()
    feature_cols = st.multiselect("Select Input Features", columns)
    target_col = st.selectbox("Select Target Column", columns)

    if feature_cols and target_col:
        X = df[feature_cols]
        y = df[target_col]

        # Step 3: Select Model
        st.header("3️⃣ Select Model")
        model_choice = st.selectbox(
            "Choose a model",
            ["K-Nearest Neighbors (Distance-based)", "Decision Tree", "Logistic Regression"]
        )

        # Step 4: Train Model
        test_size = st.slider("Test Size (%)", 10, 50, 20)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)

        if st.button("Train Model"):
            if model_choice == "K-Nearest Neighbors (Distance-based)":
                model = KNeighborsClassifier(n_neighbors=3)
            elif model_choice == "Decision Tree":
                model = DecisionTreeClassifier()
            else:
                model = LogisticRegression(max_iter=1000)

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Step 5: Show Report
            st.header("5️⃣ Model Report")
            acc = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, zero_division=0, output_dict=False)
            st.write(f"**Accuracy:** {acc:.2f}")
            st.text(report)
