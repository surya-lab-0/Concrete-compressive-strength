# import requests # for this we cant use the requests module
# from bs4 import BeautifulSoup
from selenium import webdriver #selenium is better than request it clicks button and executes the javascript also
from bs4 import BeautifulSoup
from selenium.webdriver.common.by import By
import csv
file=open('products.csv','w',newline='',encoding='utf-8')
writer=csv.writer(file)
writer.writerow(['Product','Price','Type','Vendor','Rating'])
browser=webdriver.Chrome()
browser.get('https://scrapingsandbox.com')
p=2
while True:
    soup=BeautifulSoup(browser.page_source,'html.parser')
    product=soup.find_all('h3',class_='product-name text-sm font-semibold text-card-foreground line-clamp-2 leading-snug group-hover:text-primary transition-colors')
    price=soup.find_all('span',class_='price text-base font-bold font-mono text-primary')
    type=soup.find_all('span',class_='inline-flex items-center justify-center rounded-full border border-transparent font-medium w-fit whitespace-nowrap shrink-0 [&>svg]:size-3 gap-1 [&>svg]:pointer-events-none focus-visible:border-ring focus-visible:ring-ring/50 focus-visible:ring-[3px] aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40 aria-invalid:border-destructive transition-[color,box-shadow] overflow-hidden bg-secondary text-secondary-foreground [a&]:hover:bg-secondary/90 category text-[10px] font-mono px-1.5 py-0')
    rating=soup.find_all('span',class_='rating text-[11px] font-mono text-muted-foreground')
    vendor=soup.find_all('span',class_='vendor text-[10px] font-mono uppercase tracking-wider text-muted-foreground truncate')
    for i in range(len(product)):
        print('Product:',product[i].text)
        print('Price:',price[i].text)
        print('Type:',type[i].text)
        print('Vendor:',vendor[i].text)
        print('Rating:',rating[i].text)
        print('--------------------------')
        writer.writerow([product[i].text,price[i].text,type[i].text,vendor[i].text,rating[i].text])
    try:
        button=browser.find_element(By.XPATH,f"//button[normalize-space()={p}]")
        p+=1
        button.click()
    except Exception as e:
        print('Scraping is over')
        break
        
