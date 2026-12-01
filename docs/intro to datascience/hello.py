def lo(ind,arr,n,ds,a=[]):
    if ind==n:
        ds.append(a.copy())
        return
    c=False
    if a and a[-1]<arr[ind]:
        a.append(arr[ind])
        c=True
    elif not a:
        a.append(arr[ind])
        c=True
    lo(ind+1,arr,n,ds)
    if c==True:
        a.pop()
    lo(ind+1,arr,n,ds)
ds=[]
lo(0,[1,2,9,4,7,3,11,8,14,6],10,ds)
print(len(ds))
m=[]
for i in ds:
    if len(m)<len(i):
        m=i
print(m)