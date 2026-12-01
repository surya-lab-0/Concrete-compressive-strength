import pandas as pd
import re
df=pd.read_excel(r'C:\Users\SURYA\Desktop\ids\data_visualize\DATA.xlsx')
print('Total number of records:-',len(df))
print('Total number of attributes:-',len(df.columns))
print("Number of null values per column:")
print(df.isna().sum())
df['Age']=df['Age'].astype(int)
#Study Time----------------------------------------------------
for i in range(len(df['Study Time'])):
    if type(df['Study Time'][i])==int:
        df.loc[i,'Study Time']=str(df['Study Time'][i]) + ' hours'
df['Study Time']=df['Study Time'].str.replace('to','-')
df['Study Time']=df['Study Time'].str.strip(' hours')
df['Study Time']=df['Study Time'].str.strip(' H')
for i in range(len(df['Study Time'])):
    if '(' in df['Study Time'][i]:
        a=re.findall(r'\((\d+)',df['Study Time'][i])
        df.loc[i,'Study Time']=a[0]
    else:
        a=re.findall(r'\d+',df['Study Time'][i])
        if len(a)==2:
            df.loc[i,'Study Time']=str((int(a[0])+int(a[1]))/len(a))
        else:
            df.loc[i,'Study Time']=a[0]
df['Study Time']=df['Study Time'].astype(float)
print("Study Time:-")
print(df['Study Time'])
# --------------------------------------------------
#Sleep Duration-------------------------------------
for i in range(len(df['Sleep Duration'])):
    if type(df['Sleep Duration'][i])==int:
        df.loc[i,'Sleep Duration']=str(df['Sleep Duration'][i])+' hours'
df['Sleep Duration']=df['Sleep Duration'].str.strip(' hours')
df['Sleep Duration']=df['Sleep Duration'].str.strip(' H')
df['Sleep Duration']=df['Sleep Duration'].str.replace('to','-')
df['Sleep Duration']=df['Sleep Duration'].str.replace('or','-')
for i in range(len(df['Sleep Duration'])):
    if '(' in df['Sleep Duration'][i]:
        a=re.findall(r'\((\d+)',df['Sleep Duration'][i])
        df.loc[i,'Sleep Duration']=a[0]
    elif ':' in df['Sleep Duration'][i]:
        a=re.findall(r':(\d+)',df['Sleep Duration'][i])
        if '-' in df['Sleep Duration'][i]:
            b=re.findall(r'\d+',df['Sleep Duration'][i])
            df.loc[i,'Sleep Duration']=str(((int(b[0])+(int(b[1])+(int(a[0])/60)))/2))
    elif 'hr' in df['Sleep Duration'][i]:
        hours=int(re.search(r'(\d+)hr',df['Sleep Duration'][i]).group(1))
        mins=int(re.search(r'(\d+) min',df['Sleep Duration'][i]).group(1))
        df.loc[i,'Sleep Duration']=str(hours+mins/60)
    else:
        a=re.findall(r'\d+',df['Sleep Duration'][i])
        if len(a)==2:
            df.loc[i,'Sleep Duration']=str((int(a[0])+int(a[1]))/len(a))
        else:
            df.loc[i,'Sleep Duration']=a[0]
df['Sleep Duration']=df['Sleep Duration'].astype(float)
print("Sleep Duration:-")
print(df['Sleep Duration'])
#-----------------------------------------------------------
#Preferred programming language-----------------------------
print('Preferred Programming Language:-')
df['Preferred Programming Language']=df['Preferred Programming Language'].str.replace(' and ',',')
print(df['Preferred Programming Language'])
#-----------------------------------------------------------
#Favorite Entertainment Platform----------------------------
print('Favorite Entertainment Platform:-')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('Youtube','YouTube')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('youtube','YouTube')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('youTube','YouTube')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('You tube','YouTube')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('YouTube Vlogs','YouTube')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace(' & ',',')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace(' and ',',')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('\n',',')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('Jio hotstar','Jio Hotstar')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('jio hotstar','Jio Hotstar')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('Jiohotstar','Jio Hotstar')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('juo hotstar','Jio Hotstar')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('Jio hotstar','Jio Hotstar')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('instagram','Instagram')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('pinterest','Pinterest')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace(', Hotstar',',Jio Hotstar')
df['Favorite Entertainment Platform']=df['Favorite Entertainment Platform'].str.replace('netflix','Netflix')
print(df['Favorite Entertainment Platform'])
#--------------------------------------------------------
#age-----------------------------------------------------
print(df['Age'])
#--------------------------------------------------------
for i in range(len(df['Daily Screen time'])):
    if type(df['Daily Screen time'][i])==int:
        df.loc[i,'Daily Screen time']=str(df['Daily Screen time'][i])+' hours'
df['Daily Screen time']=df['Daily Screen time'].str.strip(' hours')
df['Daily Screen time']=df['Daily Screen time'].str.strip(' H')
df['Daily Screen time']=df['Daily Screen time'].str.replace('to','-')
df['Daily Screen time']=df['Daily Screen time'].str.replace('or','-')
for i in range(len(df['Daily Screen time'])):
    a=re.findall(r'\d+',df['Daily Screen time'][i])
    if 'min' in df['Daily Screen time'][i]:
        val=int(a[0])+int(a[1])/60
        df.loc[i,'Daily Screen time']=int(a[0])+int(a[1])/60
    else:
        if len(a)==2:
            df.loc[i,'Daily Screen time']=(int(a[0])+int(a[1]))/2
        else:
            df.loc[i,'Daily Screen time']=int(a[0])
df['Daily Screen time']=df['Daily Screen time'].astype(float)
print(df['Daily Screen time'])
df.to_excel(r'C:\Users\SURYA\Desktop\ids\data_visualize\DATA.xlsx',index=False)