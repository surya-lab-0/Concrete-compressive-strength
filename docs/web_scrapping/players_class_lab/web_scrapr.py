import requests # web-request,data collect,format-html
from bs4 import BeautifulSoup # html - readable format
import csv
file=open('C:\\Users\\itsme\\Desktop\\team-7\\players.csv','w',encoding='utf-8')
writer=csv.writer(file)
url_first='https://ruthik5186.github.io/datascience7/sources/source_1.html' # link of web
response=requests.get(url_first) # request sending and data scraping
soup=BeautifulSoup(response.text,'html.parser') # html- readble format
# title=soup.find('div',class_='logo')
# print(title.text)
table1=soup.find('tr') # find first tr
t=table1.find_all('th') # find th in first tr
head=[]
for i in t:
     print(i.text,end=' ')
     head.append(i.text)
writer.writerow(head)
table1=soup.find_all('tr')
for i in table1:
    t=i.find_all('td')
    a=[]
    for j in t:
         print(j.text,end=' ')
         a.append(j.text)
    writer.writerow(a)
    print()
url_second='https://ruthik5186.github.io/datascience7/sources/source_2.html'
url_third='https://ruthik5186.github.io/datascience7/sources/source_3.html'
res2=requests.get(url_second)
res3=requests.get(url_third)
s2=BeautifulSoup(res2.text,'html.parser')
s3=BeautifulSoup(res3.text,'html.parser')
table2=s2.find_all('tr')
for i in table2:
     t2=i.find_all('td')
     b=[]
     for j in t2:
          print(j.text,end=' ')
          b.append(j.text)
     writer.writerow(b)
     print()
table3=s3.find_all('tr')
for i in table3:
     t3=i.find_all('td')
     c=[]
     for j in t3:
          print(j.text,end=' ')
          c.append(j.text)
     writer.writerow(c)
     print()

