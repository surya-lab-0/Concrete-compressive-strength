import pandas as pd
import numpy as np
df=pd.read_csv('C:\\Users\\SURYA\\Desktop\\ids\\web_scrap\\e-commerce\\products.csv')
print('Total number of rows/objects:-',len(df['Price']))
price=df['Price']
price=np.array(price)
print('Mean of prices:-',np.mean(price))
print('Highest price:-',np.max(price))
print('lowest price:-',np.max(price))
print('Total sum of the prices:-',np.sum(price))
print('---------------------------')
print('Frequency of same type products:-')
product=np.array(df['Type'])
values,count=np.unique(product,return_counts=True)
for i,j in zip(values,count):
    print(i,':',j)
print('-------------------------')
objects=set(df['Type'])
print('Type of Objects:-')
for i in objects:
    print(i)
print('-------------------------')
print('Highest price product:-\n',df.loc[df['Price'].idxmax()])
print('-------------------------')
print('Lowest price product:-\n',df.loc[df['Price'].idxmin()])