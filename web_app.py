import streamlit as st
import pandas as pd
import joblib
import time


#  Loading model
scaler= joblib.load('model/scale.pkl')
model= joblib.load('model/kmeans.pkl')

le1= joblib.load('model/le1.pkl')
le2= joblib.load('model/le2.pkl')

st.title('Customer Segmentation App')
st.subheader('Enter Customer Data')



# Collecting data from users
age= st.number_input("Age")
Education= st.selectbox('Education',['Basic','2n Cycle','Graduation','Master','PhD'])
Marital_Status= st.selectbox('Marital_Status', ['Married','Together','Divorced','Single','Widow','Alone','Absurd','YOLO'])
Income= st.number_input('Income')
amount_spent= st.number_input('Amount Spent')
purchases= st.number_input('Number Of Purchases')
web_visit= st.number_input('Number Of Web Visits')
campaign= st.number_input('Number of accepted Campaign')



#  Converting to a data frame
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

st.write(df_scaled)

# Prediction

with st.spinner("Analyzing customer..."):
  time.sleep(10)
  while True:
    cluster= model.predict(df_scaled)[0]
    if cluster == 0:
      st.success('customer among those that are the youngest, most are married and single with graduation educational status, phd holders are not in this category,they rank last in amount spent and number of purchases, they tend to visit the web a lot and they do no take campaigns')
      
    elif cluster == 1:
      st.success('customer among those who are the oldest in the group, they are the second smallest income earners,they rank second to last in the amount spent and number of purchases, they visit the web the most and are mostly PHD holders they are also mostly married')
    
    elif cluster== 2:
      st.success('customer among those that are the second highest spenders, they are mostly married or together most are graduate holders, they make the most purchases and visit the web frequently')
    
    elif cluster==3:
      st.success('customer among those that are below the median age, they spend the most and also makes the most money, they accepted campaign the most, majourity of them are married with graduation')