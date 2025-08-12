import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Title
st.title("📈 Advertising Sales Prediction App")
st.write("This app predicts Sales based on advertising budgets for TV, Radio, and Newspaper.")

# Load the dataset
@st.cache_data
def load_data():
    data = pd.read_csv("Advertising.csv")
    return data

df = load_data()

# Show the data
if st.checkbox("Show Dataset"):
    st.subheader("Dataset")
    st.dataframe(df)

# Input sliders
st.sidebar.header("Input Advertising Budget")
tv = st.sidebar.slider("TV", 0.0, 300.0, 150.0)
radio = st.sidebar.slider("Radio", 0.0, 50.0, 25.0)
newspaper = st.sidebar.slider("Newspaper", 0.0, 120.0, 20.0)

# Prepare the model
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']
model = LinearRegression()
model.fit(X, y)

# Predict
input_data = [[tv, radio, newspaper]]
predicted_sales = model.predict(input_data)

# Output
st.subheader("Predicted Sales")
st.success(f"📊 Estimated Sales: **{predicted_sales[0]:.2f}** units")

# Optional: Show correlation heatmap
if st.checkbox("Show Correlation Heatmap"):
    import seaborn as sns
    import matplotlib.pyplot as plt

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)
