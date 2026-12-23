"""Figs. 1 (principle) and 2 (architecture) as editable draw.io files and PDF/PNG, from one geometry each.
Run from anywhere: python figures/make_figs.py (writes into this folder)."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from figgen import Fig, STY
STY["lsf"]=("#ffffff","#d48a1e",2.4,False)
FS=22
# ================= Figure 2: architecture (compact, per layer, no equations) =================
STY["bg_rep"]=("#eaf1fa","#eaf1fa",0.5,False); STY["bg_nl"]=("#fcf1e6","#fcf1e6",0.5,False)
STY["bg_ln"]=("#f8f4e1","#f8f4e1",0.5,False); STY["bg_cap"]=("#e9f4e9","#e9f4e9",0.5,False); STY["bg_leg"]=("#f2f2f2","#f2f2f2",0.5,False)
STY["sq_o"]=("#f6c08f","#c9772b",1.2,False)
FSa=24; FSs=20
W=1532; a=Fig(W,538)
YN=140; YL=372; YR=(YN+YL)//2        # centre lines: nonlinear branch, linear branch, representation
H0,H1=10,470                          # top and bottom of the panels
# ---- representation (left to right, tall narrow blocks) ----
RW=500
a.box("bgr",10,H0,RW,H1-H0,[],"bg_rep",rounded=3)
a.text("tr",10,H0+4,RW,32,["Representation"],fs=23,bold=True)
hb=200
a.img("eeg",22,YR-36,62,72,"icon_stack_eeg.png"); a.text("eeg_s",3,YR+106,100,28,["$(B,C,T)$"],fs=FSs)
a.box("fb",104,YR-hb//2,62,hb,["Filter bank"],"fixed",fs=FSa,rot=True,rounded=5)
a.box("oas",186,YR-hb//2,62,hb,["OAS covariance"],"fixed",fs=FSa,rot=True,rounded=5)
a.img("sig",268,YR-27,54,54,"icon_stack_sigma.png"); a.text("sig_s",245,YR+106,100,28,["$(B,F,C,C)$"],fs=FSs)
a.box("tm",342,YR-hb//2,84,hb,["Tangent map,","shared reference"],"fixed",fs=FSa-2,rot=True,rounded=5)
for k,(x0,x1) in enumerate([(84,104),(166,186),(248,268),(322,342)]): a.edge(f"r{k}",[(x0,YR),(x1,YR)])
a.img("zst",444,YR-28,52,52,"icon_stack_z.png"); a.text("z_s",444,YR+28,52,30,["$Z_b$"],fs=FSa)
a.edge("r9",[(426,YR),(444,YR)])
XB=540                                # left edge of the branch panels
a.edge("zb",[(496,YR),(522,YR)],arrow=False)
a.edge("zb1",[(522,YR),(522,YN),(XB+20,YN)]); a.edge("zb2",[(522,YR),(522,YL),(XB+110,YL)])
BW=705
# ---- nonlinear branch ----
a.box("bgn",XB,H0,BW,245,[],"bg_nl",rounded=3)
a.text("tn",XB,H0+4,BW,32,["Nonlinear branch"],fs=23,bold=True)
a.box("lsf",XB+20,YN-44,210,88,["Learned spatial","filters, $K$ per band"],"lsf",fs=FSa-2)
for k in range(5): a.box(f"sq{k}",XB+256,YN-52+k*22,18,18,[],"sq_o",rounded=4)
a.text("sq_s",XB+220,YN+60,90,26,["$(B,FK)$"],fs=FSs-2)
a.edge("n1",[(XB+230,YN),(XB+254,YN)])
xs0=XB+318
labs=[("FC","learned"),("GELU","fixed"),("Dropout","fixed"),("FC","learned"),("LayerNorm","learned"),("FC","learned")]
for k,(t,sty) in enumerate(labs):
    a.box(f"m{k}",xs0+k*62,YN-62,48,124,[t],sty,fs=FSa-3,rot=True,rounded=5)
    if k: a.edge(f"me{k}",[(xs0+k*62-14,YN),(xs0+k*62,YN)])
a.text("ml",xs0,YN+64,6*62-14,26,["MLP"],fs=FSs,italic=True)
a.edge("n2",[(XB+280,YN),(xs0,YN)])
# ---- linear branch ----
a.box("bgl",XB,270,BW,H1-270,[],"bg_ln",rounded=3)
a.text("tl",XB,274,BW,32,["Linear branch"],fs=23,bold=True)
a.box("lr",XB+110,YL-36,470,72,["L2 logistic regression","on all coordinates"],"learned",fs=FSa)
# ---- capacity and decision ----
XC=XB+BW+15
a.box("bgc",XC,H0,255,H1-H0,[],"bg_cap",rounded=3)
a.text("tc",XC,H0+4,255,32,["Capacity"],fs=23,bold=True)
a.box("se",XC+17,60,221,72,["1-SE rule on","training subjects"],"fixed",fs=FSa-2)
a.box("bl",XC+17,220,221,64,["Weighted blend"],"fixed",fs=FSa)
a.box("dc",XC+17,338,221,72,["Mean segment","probability"],"fixed",fs=FSa-2)
a.text("out",XC,428,255,30,["MDD / healthy"],fs=FSa,bold=True)
xm=XC+127
a.edge("c0",[(xm,132),(xm,220)]); a.text("lam",xm-36,160,26,30,["$\\lambda$"],fs=FSa,align="left")
a.edge("c1",[(xm,284),(xm,338)]); a.edge("c2",[(xm,410),(xm,427)])
xe=xs0+6*62-14
a.edge("zm",[(xe,YN),(XC-9,YN),(XC-9,240),(XC+17,240)])
a.text("zm_l",xe+4,YN-42,60,30,["$z_{\\mathrm{MLP}}$"],fs=FSs,align="left")
a.edge("zl",[(XB+580,YL),(XC-9,YL),(XC-9,264),(XC+17,264)])
a.text("zl_l",XB+598,YL-42,60,30,["$z_{\\mathrm{lin}}$"],fs=FSs,align="left")
# ---- legend ----
a.box("bgg",10,482,W-20,46,[],"bg_leg",rounded=3)
a.box("lg1",25,492,40,26,[],"learned",rounded=4); a.text("lg1t",72,489,110,32,["learned"],fs=FSs,align="left")
a.box("lg2",175,492,40,26,[],"fixed",rounded=4); a.text("lg2t",222,489,300,32,["fixed or fitted"],fs=FSs,align="left")
a.text("dims",440,489,1060,32,["$B$ batch, $C$ channels, $T$ time points, $F$ bands, $K$ filters per band"],fs=FSs,align="left")
a.drawio("fig_architecture.drawio","TPRNet architecture"); a.render("fig_architecture")

# ================= Figure 1: principle =================
p=Fig(1625,470)
Y=62; Hh=280
xs={}; x=15
for id,w in [("eeg",175),("fb",175),("cov",205),("tan",360),("cls",285),("dec",235)]:
    xs[id]=(x,w); x+=w+(28 if id!="tan" else 45)
p.text("ha",15,6,900,34,["(a) Representation"],fs=24,bold=True,align="left")
p.edge("la",[(15,46),(xs["tan"][0]+360,46)],arrow=False,color="#5b84bf",width=3)
p.text("hb",xs["cls"][0],6,560,34,["(b) Capacity-adaptive classifier"],fs=24,bold=True,align="left")
p.edge("lb",[(xs["cls"][0],46),(xs["dec"][0]+235,46)],arrow=False,color="#5ea85e",width=3)
def blk(id,title,sty,bottom,icons):
    x,w=xs[id]; tl=[title] if isinstance(title,str) else title
    p.box(id,x,Y,w,Hh,tl,sty,fs=23,bold_first=len(tl),valign="top")
    for i,(f,iw,ih,dx) in enumerate(icons):
        p.img(f"{id}_i{i}",x+w/2+dx-iw/2,Y+130-ih/2,iw,ih,f)
    p.text(id+"_b",x+4,Y+Hh-92,w-8,80,bottom,fs=FS)
blk("eeg","EEG segment","grey",["$C\\times T$"],[("icon_eeg.png",125,88,0)])
blk("fb","Filter bank","grey",["5 bands:","$\\delta,\\theta,\\alpha,\\beta,\\gamma$"],[("icon_fb.png",125,88,0)])
blk("cov",["Band","covariance"],"blue",["OAS, $\\Sigma_b$","($C\\times C$, SPD)"],[("icon_cov.png",86,86,0)])
blk("tan","Tangent space","rep",["$Z_b=\\log(M^{-1/2}\\Sigma_b M^{-1/2})$","$M$: one reference for all","persons, full rank"],[("icon_tanmat.png",90,90,-75),("icon_surf.png",92,78,75)])
blk("cls",["Capacity-adaptive","classifier"],"cap",["linear + nonlinear branch;","$\\lambda=0$ gives the","linear model"],[("icon_cls.png",120,80,0)])
blk("dec","Subject decision","dec",["mean probability","over segments:","MDD / healthy"],[("icon_dec.png",130,76,0)])
order=["eeg","fb","cov","tan","cls","dec"]
for a1,b1 in zip(order[:-1],order[1:]):
    x0=xs[a1][0]+xs[a1][1]; x1=xs[b1][0]
    p.edge(f"ar_{a1}",[(x0,Y+Hh/2),(x1,Y+Hh/2)])
TY=Y+Hh+40
tx,tw=xs["tan"]; cx,cw=xs["cls"]
p.box("r2",tx,TY,175,82,["R2  No compression","before the logarithm"],"req",fs=19)
p.box("r3",tx+185,TY,175,82,["R3  One reference","for all persons"],"req",fs=19)
p.box("r1",cx+(cw-210)/2,TY,210,82,["R1  $\\lambda$ chosen on","the training subjects"],"req",fs=19)
for id,c in [("c2",tx+87),("c3",tx+272),("c1",cx+cw/2)]:
    p.edge(id,[(c,Y+Hh),(c,TY)],arrow=False,dashed=True,color="#c9a93a",width=1.5)
p.drawio("fig_principle.drawio","TPRNet principle"); p.render("fig_principle")
print("W fig1", x)
