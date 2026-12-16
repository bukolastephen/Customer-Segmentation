import streamlit as st
import pandas as pd
import joblib
import time


@st.cache_resource
def load_artifacts():
    scaler = joblib.load(r'model\scaler.pkl')   # trained KMeans (4 clusters)
    model = joblib.load(r'model\k_means.pkl')   # trained KMeans (4 clusters)
    le1 = joblib.load(r'model\le1.pkl')         # LabelEncoder for Education
    le2 = joblib.load(r'model\le2.pkl')         # LabelEncoder for Marital_Status
    return scaler, model, le1, le2


scaler, model, le1, le2 = load_artifacts()

st.title('Customer Segmentation App')
st.subheader('Enter Customer Data')



# Collecting data from users


with st.form("customer_form"):
  age= st.slider("Age", min_value=15, max_value=100)
  Education= st.selectbox('Education',list(le1.classes_))
  Marital_Status= st.selectbox('Marital_Status', list(le2.classes_))
  Income= st.slider('Income', min_value= 1000, max_value= 100000)
  amount_spent= st.slider('Amount Spent', min_value=0, max_value= 10000)
  purchases= st.slider('Number Of Purchases', min_value=0, max_value= 500, step= 1)
  web_visit= st.slider('Number Of Web Visits', min_value=0, max_value= 30, step= 1)
  campaign= st.slider('Number of accepted Campaign', min_value=0, max_value= 5)
  submitted= st.form_submit_button("Predict segment")


# Prediction

with st.spinner("Analyzing customer..."):
  time.sleep(10)  # Simulate a delay for better UX
  if submitted:
    df= pd.DataFrame({
    'age':age,
    'Education': Education,
    'Marital_Status': Marital_Status,
    'Income': Income,
    'amount_spent': amount_spent,
    'purchases': purchases,
    'NumWebVisitsMonth': web_visit,
    'campaign': campaign},
    index=[1])

    # Encoding Categorical Varribles
    df['Education']= le1.transform(df['Education'])

    df['Marital_Status']= le2.transform(df['Marital_Status'])

      #  Scaling
    df_scaled= scaler.transform(df)

    cluster= int(model.predict(df_scaled)[0])
    if cluster == 0:
        st.success('customer among those that are the youngest, most are married and single with graduation educational status, phd holders are not in this category,they rank last in amount spent and number of purchases, they tend to visit the web a lot and they do no take campaigns')
        
    elif cluster == 1:
        st.success('customer among those who are the oldest in the group, they are the second smallest income earners,they rank second to last in the amount spent and number of purchases, they visit the web the most and are mostly PHD holders they are also mostly married')
      
    elif cluster== 2:
        st.success('customer among those that are the second highest spenders, they are mostly married or together most are graduate holders, they make the most purchases and visit the web frequently')
      
    elif cluster==3:
        st.success('customer among those that are below the median age, they spend the most and also makes the most money, they accepted campaign the most, majourity of them are married with graduation')