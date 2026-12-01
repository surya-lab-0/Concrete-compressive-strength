import pandas as pd
df=pd.read_csv('C:\\Users\\SURYA\\Desktop\\ids\\web_scrap\\e-commerce\\products.csv')
df['Price']=df['Price'].str.replace('$','')
df['Price']=df['Price'].astype(float)
df['Price']=(df['Price']*95).round(2)
df.to_csv('C:\\Users\\SURYA\\Desktop\\ids\\web_scrap\\e-commerce\\products.csv',index=False)
