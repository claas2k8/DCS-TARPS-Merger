import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import cv2 as cv, numpy as np, zipfile, re, json,base64,sys,webbrowser
from pathlib import Path
cv.setNumThreads(4)

def features(a, enhanced=False):
    if enhanced:
        a=cv.createCLAHE(clipLimit=2., tileGridSize=(8,8)).apply(a)
    k,d=cv.SIFT_create(3800 if enhanced else 3200,
          contrastThreshold=.008 if enhanced else .04).detectAndCompute(
              cv.GaussianBlur(a,(3,3) if enhanced else (5,5),.65 if enhanced else 1),None)
    return np.float32([i.pt for i in k]).reshape(-1,2),d

def sift_matches(f,g,size):
    x,d=f
    q,p=g
    if d is None or p is None or len(d)<4 or len(p)<4:
        return None
    pairs=cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64)).knnMatch(d,p,2)
    m=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance<.74*pair[1].distance]
    # Avoid counting the same matched feature more than once.
    m=sorted(m,key=lambda t:t.distance)
    seen=set()
    m=[t for t in m if t.trainIdx not in seen and not seen.add(t.trainIdx)]
    if len(m)<12:return None
    u=np.array([x[t.queryIdx] for t in m])
    v=np.array([q[t.trainIdx] for t in m])
    unit=size/2048.
    h,b=cv.estimateAffinePartial2D(u,v,ransacReprojThreshold=max(2,65*unit))
    if h is None:return None
    scale=np.linalg.norm(h[:,0])
    if not .65<=scale<=1.55:return None
    sel=np.linalg.norm(v-u@h[:,:2].T-h[:,2],axis=1)<max(3,140*unit)
    if sel.sum()<12 or sel.mean()<.4:return None
    u,v=u[sel],v[sel]
    # Require matches distributed in both spatial directions.
    if min(np.ptp(u,axis=0))<size*.12:return None
    if min(np.linalg.eigvalsh(np.cov(u.T)))<(size*.035)**2:return None
    return u,v

def patch_matches(a,b):
    # Compare large image patches, useful where individual corners are scarce.
    # Reject low contrast, ambiguous repeated patterns, and isolated matches.
    size=a.shape[0]
    n=min(size,512)
    aa=cv.resize(a,(n,n),interpolation=cv.INTER_AREA)
    bb=cv.resize(b,(n,n),interpolation=cv.INTER_AREA)
    p=max(24,int(n*.24))
    step=max(1,(n-p)//6)
    u=[];v=[]
    def find(template,search):
        if float(template.std())<1.6:return None
        scores=cv.matchTemplate(search,template,cv.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv.minMaxLoc(scores)
        if score<.70:return None
        radius=max(4,p//5)
        scores[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]=-1
        if score-float(scores.max())<.045:return None
        return np.array([x,y],dtype=float)
    for y in range(0,n-p+1,step):
        for x in range(0,n-p+1,step):
            loc=find(aa[y:y+p,x:x+p],bb)
            if loc is None:continue
            xx,yy=loc.astype(int)
            back=find(bb[yy:yy+p,xx:xx+p],aa)
            if back is None or np.linalg.norm(back-[x,y])>max(3,n*.014):continue
            u.append([x+p/2,y+p/2])
            v.append(loc+p/2)
    if len(u)<8:return None
    u,v=np.float32(u),np.float32(v)
    h,b=cv.estimateAffinePartial2D(u,v,ransacReprojThreshold=max(2,n*.025))
    if h is None:return None
    scale=np.linalg.norm(h[:,0])
    if not .65<=scale<=1.55:return None
    sel=b.ravel().astype(bool)
    if sel.sum()<8 or sel.mean()<.60:return None
    if min(np.ptp(u[sel],axis=0))<n*.18:return None
    return u[sel]*size/n,v[sel]*size/n

def matches(frames):
    fs=[]
    ext={}
    edges=[]
    for i,a in enumerate(frames):
        print('Matching frame',i+1,'of',len(frames),flush=True)
        fs.append(features(a))
        for j in range(i-1,max(-1,i-4),-1):
            pair=sift_matches(fs[i],fs[j],a.shape[0])
            method='SIFT'
            if pair is None or len(pair[0])<60:
                for k in (i,j):
                    if k not in ext:ext[k]=features(frames[k],True)
                extra=sift_matches(ext[i],ext[j],a.shape[0])
                if extra is not None and (pair is None or len(extra[0])>len(pair[0])):
                    pair=extra;method='low contrast SIFT'
            if pair is None:
                pair=patch_matches(a,frames[j])
                method='patch correlation'
            if pair is None:continue
            u,v=pair
            print(f'  {j+1} -> {i+1}: {len(u)} matches ({method})',flush=True)
            edges.append((i,j,u,v))
        if i and (not edges or edges[-1][0]!=i):
            raise ValueError(f'No reliable overlap at frame {i+1}. Even the low-detail methods could not verify a match. Try a continuous strip with more overlap.')
        for k in list(ext):
            if k<=i-3:del ext[k]
    return edges

def basis(p):
    x,y=p.T
    return np.column_stack([np.ones_like(x),x,y,x*x,x*y,y*y,x**3,x*x*y,x*y*y,y**3])

def fit(edges,N,r):
    # Solve all frame maps together. Progressive robust weights suppress mismatches.
    rows=[]
    for i,j,u,v in edges:
        rows.append((i,j,basis(u.astype(float)/r-1),basis(v.astype(float)/r-1)))
    C=np.zeros((N,10,2))
    C[:,1:3]=np.eye(2)
    prior=C.copy()
    support=np.zeros(N)
    for i,j,u,v in edges:
        support[i]+=len(u);support[j]+=len(v)
    sparse_weight=np.maximum(1,180/np.maximum(support,1))
    for s in [None,40,15,6,3,2,2,2,2,2,2,2]:
        reg=np.tile([0,5,5,2,2,2,1,1,1,1],(N,1)).astype(float)
        reg*=sparse_weight[:,None]**2
        reg[N//2,0]=1e5
        A=np.diag(reg.ravel())
        B=A@prior.reshape(-1,2)
        for i,j,u,v in rows:
            e=(u@C[i]-v@C[j])*r
            w=1 if s is None else 1/(1+(e**2).sum(1,keepdims=True)/s**2)
            z=np.c_[u,-v]
            idx=np.r_[10*i:10*i+10,10*j:10*j+10]
            A[np.ix_(idx,idx)]+=z.T@(w*z)
        C=np.linalg.solve(A,B).reshape(N,10,2)
    errors=[]
    for i,j,u,v in rows:
        err=np.linalg.norm(u@C[i]-v@C[j],axis=1)*r
        print(i,j,len(err),np.round(np.percentile(err,[50,90]),2))
        if i==j+1 and np.median(err)>max(4,12*r/1024):raise ValueError(f'Poor alignment near frame {i+1}')
        errors.extend(err)
    return C,float(np.median(errors))

def refine(edges,C,r):
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    n=21
    def stencil(i,u):
        t=np.clip(u*(n-1)/(2*r),0,n-1.00001)
        x,y=t.astype(int).T
        a,b=(t-t.astype(int)).T
        return (i*n*n+x+y*n)[:,None]+[0,1,n,n+1],np.column_stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
    idx=[];val=[];diff=[];adj=[]
    for i,j,u,v in edges:
        l,a=stencil(i,u);k,b=stencil(j,v)
        idx.append(np.c_[l,k]);val.append(np.c_[a,-b])
        diff.append((basis(v.astype(float)/r-1)@C[j]-basis(u.astype(float)/r-1)@C[i])*r)
        adj.extend([True]*len(u))
    D=np.vstack(diff)
    count=len(C)*n*n
    M=sparse.csr_matrix((np.vstack(val).ravel(),(np.arange(len(D)).repeat(8),np.vstack(idx).ravel())),shape=(len(D),count))
    ids=np.arange(count).reshape(-1,n,n)
    def delta(axis):
        a,b=(np.take(ids,range(n-1),axis=axis).flatten(),np.take(ids,range(1,n),axis=axis).flatten())
        return sparse.eye(count,format='csr')[a]-sparse.eye(count,format='csr')[b]
    L=sparse.vstack([delta(1),delta(2)])
    support=np.zeros(len(C))
    for i,j,u,v in edges:
        support[i]+=len(u);support[j]+=len(v)
    strength=np.maximum(1,180/np.maximum(support,1))
    R=.065*(L.T@L)+.006*sparse.diags(np.repeat(strength**2,n*n))
    z=np.zeros((count,2))
    for scale in [12,7,4,2,1.5]:
        w=1/(1+np.sum((D-M@z)**2,axis=1)/scale**2)
        T=M.T@sparse.diags(w)
        z=spsolve(T@M+R,T@D)
    e=np.linalg.norm(D-M@z,axis=1)[adj]
    print('Mesh error',np.percentile(e,[50,90]))
    return z.reshape(-1,n,n,2)/r,float(np.median(e))

def offset(p,mesh):
    t=np.clip((p+1)*10,0,19.999999)
    x,y=t.astype(int).T
    a,b=(t-t.astype(int)).T[:,:,None]
    return (mesh[y,x]*(1-a)+mesh[y,x+1]*a)*(1-b)+(mesh[y+1,x]*(1-a)+mesh[y+1,x+1]*a)*b

def render(frames,C,r,Z):
    grid=np.mgrid[-1:1:91j,-1:1:91j].reshape(2,-1).T
    maps=basis(grid)@C+np.array([offset(grid,z) for z in Z])
    lo=np.floor(maps.min((0,1))*r)-2
    wh=np.ceil(maps.max((0,1))*r-lo+3).astype(int)
    if max(wh)>32000 or np.prod(wh)>95000000:raise ValueError('Strip too large. Split into shorter passes.')
    out=np.zeros(tuple(wh[::-1]),np.float32)
    weights=np.zeros_like(out)
    for a,c,g,z in zip(frames,C,maps,Z):
        # Invert the smooth forward warp on a dense lattice.
        x,y=np.floor(g.min(0)*r-lo).astype(int)
        W,H=np.ceil(g.max(0)*r-lo-[x,y]+1).astype(int)
        h,w=H//6+1,W//6+1
        dest=(np.indices((h,w))[::-1].reshape(2,-1).T+.5)*[W/w,H/h]-.5
        dest=(dest+[x,y]+lo)/r
        inv=np.linalg.inv(c[1:3])
        p=(dest-c[0])@inv
        for _ in range(14):
            p+= (dest-(basis(p)@c+offset(p,z)))@inv
            np.clip(p,-1.6,1.6,out=p)
        valid=(abs(p)<1).all(1)
        if valid.sum()<100 or np.percentile(np.linalg.norm(((basis(p)@c+offset(p,z))-dest)[valid],axis=1),95)*r>2:
            raise ValueError('Unstable distortion fit. Try a shorter pass.')
        xy=cv.resize(((p+1)*r).astype('f').reshape(h,w,2),(W,H),interpolation=cv.INTER_LINEAR)
        img=cv.remap(a,xy,None,cv.INTER_LINEAR)
        dist=np.max(abs(xy-r),axis=2)
        score=np.clip((r-max(1,5*r/1024)-dist)/max(4,80*r/1024),0,1)*np.exp(-16*(dist/r)**2)
        sl=np.s_[y:y+H,x:x+W]
        out[sl]+=score*img
        weights[sl]+=score
    return np.clip(out/np.maximum(weights,1e-10),0,255).astype('uint8'),(C[:,0]+Z[:,10,10])*r-lo

def resolve_folder(folder):
    folder=Path(folder)
    if any(f.is_file() and re.search(r"KS-87.*\.png$",f.name,re.I) for f in folder.rglob("*")):
        return folder
    archives=sorted(f for f in folder.rglob("*") if f.is_file() and f.suffix.lower()==".zip")
    if len(archives)==1:return archives[0]
    if len(archives)>1:raise ValueError("This folder contains several ZIP archives. Select one archive using the ZIP button.")
    raise ValueError("No matching KS-87 PNG images or ZIP archive found in this folder.")

def readpass(src):
    if isinstance(src,Path) and src.is_dir():src=resolve_folder(src)
    z=zipfile.ZipFile(src) if isinstance(src,Path) and src.is_file() else None
    names=z.namelist() if z else (list(src.rglob('*')) if isinstance(src,Path) else src)
    names=sorted([f for f in names if re.search(r'KS-87.*\.png$',Path(f).name,re.I) and (z or Path(f).is_file())],key=lambda f:Path(f).name.lower())
    if not 2<=len(names)<=30:raise ValueError('Select 2–30 KS-87 PNG frames from one strip.')
    if len({Path(f).name.lower() for f in names})!=len(names):raise ValueError('Duplicate frame filenames found. Choose a folder with only one copy of each exposure.')
    frames=[];gps=[]
    for f in names:
        m=re.search(r'([NS])(\d+)-(\d+)-(\d+) ([EW])(\d+)-(\d+)-(\d+)',Path(f).name)
        if not m:raise ValueError('Missing position in '+Path(f).name)
        def deg(k):return (1 if m[k] in 'NE' else -1)*(int(m[k+1])+int(m[k+2])/60+int(m[k+3])/3600)
        gps.append([deg(1),deg(5)])
        if z and z.getinfo(f).file_size>50000000:raise ValueError('Oversized frame')
        a=cv.imdecode(np.frombuffer(z.read(f) if z else Path(f).read_bytes(),np.uint8),0)
        if a is None or a.shape[0]!=a.shape[1] or (frames and frames[0].shape!=a.shape):raise ValueError('Need matching square images')
        frames.append(a)
    if z:z.close()
    return frames,gps

def build(src, resolution=1.):
    frames,gps=readpass(src)
    if resolution<1:
        n=max(128,round(frames[0].shape[0]*resolution))
        frames=[cv.resize(a,(n,n),interpolation=cv.INTER_AREA) for a in frames]
    r=frames[0].shape[0]/2
    C,error=fit((edges:=matches(frames)),len(frames),r)
    Z,error=refine(edges,C,r)
    print('Rendering mosaic...',flush=True)
    img,centers=render(frames,C,r,Z)
    print(img.shape,centers,error)
    return img,dict(centers=centers.tolist(),gps=gps,error=error)

def save(img,d,path):
    html=Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    png=base64.b64encode(cv.imencode('.png',img)[1]).decode()
    path.write_text(html.replace('__DATA__',json.dumps(d)).replace('__PNG__',png),encoding='utf8')

def output_path(src):
    from datetime import datetime
    folder=src if isinstance(src,Path) and src.is_dir() else (src if isinstance(src,Path) else Path(src[0])).parent
    stem='TARPS_pass_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    dst=folder/(stem+'.html')
    i=1
    while dst.exists():
        dst=folder/(stem+'_'+str(i)+'.html')
        i+=1
    return dst

def launch():
    import tkinter as tk
    from tkinter import ttk, filedialog as fd, messagebox as msg
    import threading, queue

    root=tk.Tk()
    root.title('TARPS/RGS-87')
    badge=Path(__file__).with_name('patch.png')
    if badge.exists():
        icon=tk.PhotoImage(file=str(badge))
        root.iconphoto(True,icon.subsample(max(1,icon.width()//64)))
    root.geometry('560x360')
    root.minsize(500,340)
    root.option_add('*Font', '{Segoe UI} 10' if os.name=='nt' else 'TkDefaultFont')
    root.configure(background='#101820')
    style=ttk.Style(root)
    style.theme_use('clam')
    style.configure('.',background='#101820',foreground='#e5edf1')
    style.configure('TButton', background='#253746',foreground='#e5edf1',padding=9)
    style.map('TButton',background=[('active','#395e6f'),('disabled','#19252c')],foreground=[('disabled','#85919a')])
    style.configure('TCombobox',fieldbackground='#253746',background='#253746',foreground='#e5edf1',arrowcolor='#e5edf1')
    style.map('TCombobox',fieldbackground=[('readonly','#253746')],foreground=[('readonly','#e5edf1')])
    style.configure('TProgressbar',troughcolor='#253746',background='#70dac8')
    wrap=ttk.Frame(root,padding=22)
    wrap.pack(fill='both',expand=True)
    ttk.Label(wrap,text='TARPS/RGS-87',font=('Segoe UI',20,'bold')).pack(anchor='w')
    ttk.Label(wrap,text='Select a folder containing a continuous sequence of photographs.',wraplength=500).pack(anchor='w',pady=(4,16))
    opts=ttk.Frame(wrap);opts.pack(fill='x',pady=(0,12))
    ttk.Label(opts,text='Output resolution').pack(side='left')
    choice=ttk.Combobox(opts,state='readonly',width=22,values=['100% — Full detail','75% — Reduced','50% — Fast','25% — Small'])
    choice.current(0);choice.pack(side='right')
    pane=ttk.Frame(wrap);pane.pack(fill='x')
    buttons=[]
    q=queue.Queue()
    result=None
    busy=False
    status=tk.StringVar(value='Automatic low-detail matching is enabled.')
    location=tk.StringVar(value='The completed HTML is saved in the selected folder.')
    def lock(on):
        nonlocal busy
        busy=on
        for b in buttons:b.configure(state='disabled' if on else 'normal')
        choice.configure(state='disabled' if on else 'readonly')
        if on:bar.start(12)
        else:bar.stop()
    def process(src):
        nonlocal result
        if not src:return
        result=None
        open_button.configure(state='disabled')
        resolution=[1.,.75,.5,.25][choice.current()]
        status.set('Reading images and matching overlap...')
        location.set(str(src) if isinstance(src,Path) else f'{len(src)} selected image files')
        lock(True)
        def work():
            # Only the main thread accesses Tk.
            try:
                dst=output_path(src)
                img,data=build(src,resolution)
                save(img,data,dst)
                q.put(('done',dst))
            except Exception as e:
                q.put(('error',str(e)))
        threading.Thread(target=work,daemon=True).start()
    def select_folder():
        f=fd.askdirectory(title='Choose folder containing TARPS images',mustexist=True)
        if f:process(Path(f))
    def select_zip():
        f=fd.askopenfilename(title='Choose TARPS ZIP',filetypes=[('ZIP archives','*.zip')])
        if f:process(Path(f))
    def select_files():
        f=fd.askopenfilenames(title='Choose PNG frames',filetypes=[('PNG images','*.png')])
        if f:process(list(f))
    for label,fn in [('Choose folder',select_folder),('Choose ZIP',select_zip),('Choose PNGs',select_files)]:
        b=ttk.Button(pane,text=label,command=fn)
        b.pack(side='left',fill='x',expand=True,padx=(0,5))
        buttons.append(b)
    bar=ttk.Progressbar(wrap,mode='indeterminate')
    bar.pack(fill='x',pady=(19,12))
    ttk.Label(wrap,textvariable=status,wraplength=500,foreground='#82dfd1').pack(anchor='w')
    ttk.Label(wrap,textvariable=location,wraplength=500,foreground='#aabecb').pack(anchor='w',pady=(5,12))
    def open_result():
        if result:webbrowser.open(result.resolve().as_uri())
    open_button=ttk.Button(wrap,text='Open last mosaic',command=open_result,state='disabled')
    open_button.pack(anchor='w')
    def poll():
        nonlocal result
        try:
            kind,value=q.get_nowait()
            lock(False)
            if kind=='done':
                result=value
                status.set('Mosaic complete.')
                location.set(str(result))
                open_button.configure(state='normal')
                open_result()
            else:
                status.set('Could not complete the mosaic.')
                location.set(value)
                msg.showerror('TARPS Merger',value,parent=root)
        except queue.Empty:pass
        root.after(100,poll)
    def close():
        if busy:
            msg.showinfo('Processing','Please wait for the current merge to finish.',parent=root)
        else:root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    root.after(100,poll)
    root.mainloop()

if __name__=='__main__':
    launch()
