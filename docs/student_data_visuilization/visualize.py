import pandas as pd
path=r'C:\Users\SURYA\Desktop\ids\data_visualize\DATA.xlsx'
df=pd.read_excel(path)
print("Task 1:Understanding The Data")
print("Number of records:-",len(df))
print('Number of attributes:-',len(df.columns))
print("----Missing values count per column----")
print(df.isna().sum())
#----------------------------------------------------------
# a=df['Favorite Entertainment Platform'].str.split(',')
# l=[]
# for i in a:
#     for j in i:
#         l.append(j.strip())
# l=[i for i in l if i!='']
# l.remove('Watching some fictional or comedy or horror films')
# l.append('films')
# from collections import Counter
# a=Counter(l)
# import matplotlib.pyplot as plt
# plt.bar(a.keys(),a.values())
# plt.xlabel('Entertainment platform')
# plt.ylabel('Number of users')
# plt.title('Favorite Entertainment program')
# plt.tight_layout()
# plt.xticks(rotation=90)
# plt.savefig('bar.png',bbox_inches='tight')
# plt.show()
#----------------------------------------------
import matplotlib.pyplot as plt
# plt.hist(df['Daily Screen time'])
# plt.xlabel('Range')
# plt.ylabel('Frequency')
# plt.title("Daily Screen Time")
# plt.savefig('hist.png',bbox_inches='tight')
# plt.show()
#------------------------------------------
# a=df['Preferred Programming Language'].str.split(',')
# l=[]
# for i in a:
#     for j in i:
#         l.append(j.strip())
# l=[i for i in l if i!='']
# from collections import Counter
# a=Counter(l)
# plt.pie(a.values(),labels=a.keys())
# plt.title('Preferred Programming language')
# plt.savefig('pie.png',bbox_inches='tight')
# plt.show()
#----------------------------------------
# print(len(df['Sleep Duration']))
# print(len(df['Study Time']))
# plt.scatter(df['Study Time'],df['Sleep Duration'])
# plt.xlabel('Study Time')
# plt.ylabel('Sleep Duration')
# plt.title('Sleep Time vs Study Time')
# plt.savefig('scatter.png',bbox_inches='tight')
# plt.show()
#---------------------------------------\
# plt.boxplot(df['Daily Screen time'])
# plt.ylabel('Screen time')
# plt.title('Daily Screen Time')
# plt.savefig('box.png',bbox_inches='tight')
# plt.show()
co=df['Study Time'].corr(df['Sleep Duration'])
print(co)