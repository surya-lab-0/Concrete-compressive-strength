import pandas as pd
import numpy as np
df=pd.read_csv('C:\\Users\\SURYA\\Desktop\\ids\\web_scrap\\players_class_lab\\players.csv')
df['Player']=df['Player'].str.capitalize()
print('Total number of records:-',len(df['Player']))
print('------------------------')
values,count=np.unique(df['Player'],return_counts=True)
print('Records of each player:-\n')
records={}
for i,j in zip(values,count):
    print(i,':',j)
    records[i]=j
print('------------------------')
runs=np.array(df['Runs'])
print('Total number of runs by all players:-',sum(runs))
print('Average number of runs:-',runs.mean())
print('------------------------')
print('Highest runs scored by:-\n')
print(df.loc[df['Runs'].idxmax()])
print('------------------------')
player=values.copy()
run=[]
for i in player:
    run.append(df.loc[df['Player']==i]['Runs'].sum())
import matplotlib.pyplot as plt
plt.bar(player,run)
# plt.pie(run,labels=player)
plt.xticks(rotation=45)
plt.show()
