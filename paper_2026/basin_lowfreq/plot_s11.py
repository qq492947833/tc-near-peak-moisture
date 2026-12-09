"""Wind-matched spatial diagnostics at 700 hPa in the >16 d window."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, DPI = 180, 138, 900
INK, GREEN, ORANGE = "#233A46", "#418D79", "#CC7445"
REGIONS = ("0–300", "300–800", "inner minus outer")
SCOPES = ("B_common", "C_common", "D_paired")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(source):
    data = []
    for name, prefix in [("lowfreq_spatial_contrasts.csv", "LF-E"),
                         ("lowfreq_temperature_structure.csv", "LF-T")]:
        with (source / name).open(encoding="utf-8-sig", newline="") as stream:
            for i, row in enumerate(csv.DictReader(stream), 1):
                data.append(dict(row, entry_id=f"{prefix}{i:03d}", source_file=name, csv_row=i+1))
    result = []

    def take(panel, metric, scope, region, col, role):
        found = [r for r in data if (r["scope"], r["region"], r["metric"]) == (scope, region, metric)]
        if len(found) != 1:
            raise ValueError((metric, scope, region, len(found)))
        r = found[0]
        unit, factor, display = {"APE": ("J kg-1", 1, "J kg⁻¹"),
                                 "C_A_to_K": ("W kg-1", 10000, "10⁻⁴ W kg⁻¹"),
                                 "T": ("K", 1, "K"), "RMS": ("K", 1, "K")}[metric]
        assert r["unit"] == unit and [int(r[k]) for k in ("n_sid","n_events","n_pairs")] == [108,115,165]
        lo, hi = r[col+"_lo"], r[col+"_hi"]
        assert bool(lo) == bool(hi)
        if lo:
            assert float(lo) <= float(r[col]) <= float(hi)
        else:
            assert panel == "d"
        result.append(dict(figure="Supplementary Fig. 11", panel=panel, role=role,
            entry_id=r["entry_id"], worksheet="Lowfreq spatial contrasts", source_file=r["source_file"],
            csv_row=r["csv_row"], scope=scope, metric=metric, region=region, region_unit="km",
            radius_midpoint_km=(sum(map(int, region.split("–")))//2 if panel=="d" else ""),
            phase={"rise":"Recovery","decay":"Decay","difference":"Recovery minus decay"}[col],
            source_field=col, estimate=r[col], ci_lower=lo, ci_upper=hi, source_unit=unit,
            display_multiplier=factor, display_unit=display, n_sid=r["n_sid"],
            n_events=r["n_events"], n_pairs=r["n_pairs"], pressure_hpa=700, window=">16 d",
            interval="95% paired SID percentile" if lo else "descriptive, no interval",
            statistic={"APE":"MWT dry APE", "C_A_to_K":"MWT same-window APE-to-KE conversion",
                       "T":"signed MWR temperature anomaly", "RMS":"area RMS of MWR temperature anomaly per record, then mean over bins, events and cyclones"}[metric]))
    for panel, metric in [("a","APE"),("b","C_A_to_K")]:
        for j in range(3):
            take(panel,metric,SCOPES[j],REGIONS[j],"difference","bar" if j<2 else "paired contrast")
    for col in ("rise","decay"):
        for j in range(2):
            take("c","T",SCOPES[j],REGIONS[j],col,"stage mean")
    take("c","T",SCOPES[2],REGIONS[2],"difference","paired contrast")
    for i in range(0,800,100):
        take("d","RMS","radial_descriptive",f"{i}–{i+100}","difference","radial contrast")
    buf=io.StringIO(newline="")
    writer=csv.DictWriter(buf, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    return result,buf.getvalue().encode("utf-8")


def values(rows):
    return np.array([[float(r[k])*r["display_multiplier"] if r[k] else np.nan
                      for k in ("estimate","ci_lower","ci_upper")] for r in rows]).T


def interval(row):
    v,l,h=values([row])[:,0]
    return f"{v:+.2f} [{l:.2f}, {h:.2f}]".replace("-","−")


def errors(y,l,h):
    return np.array([y-l,h-y])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=ROOT/"s11_inputs")
    parser.add_argument("--out",type=Path,default=Path("output"))
    parser.add_argument("--write-map",type=Path,help="Write the source crosswalk and exit.")
    args=parser.parse_args()
    rows,encoded=records(args.input)
    if args.write_map:
        args.write_map.write_bytes(encoded)
        return
    if (ROOT/"figure_data_map.csv").read_bytes().replace(b"\r\n",b"\n") != encoded:
        raise ValueError("Source crosswalk differs from the released figure.")
    panels={k:[r for r in rows if r["panel"]==k] for k in "abcd"}
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    mpl.rcdefaults()
    mpl.rcParams.update({"font.family":"Arial","mathtext.fontset":"custom","mathtext.rm":"Arial","mathtext.it":"Arial:italic","mathtext.bf":"Arial:bold","mathtext.default":"regular","font.size":9,"axes.labelsize":9,
        "axes.unicode_minus":True,"axes.spines.top":False,"axes.spines.right":False,
        "axes.linewidth":0.7,"axes.edgecolor":INK,"axes.labelcolor":INK,
        "text.color":INK,"xtick.color":INK,"ytick.color":INK,"xtick.labelsize":9,
        "ytick.labelsize":9,"xtick.major.size":3,"ytick.major.size":3,
        "xtick.major.width":0.7,"ytick.major.width":0.7,"pdf.fonttype":42,
        "savefig.bbox":None,"savefig.transparent":False,"legend.frameon":False})
    fonts={weight:sha(Path(fm.findfont(fm.FontProperties(family="Arial",weight=weight),
                                     fallback_to_default=False))) for weight in ("normal","bold")}
    fig=plt.figure(figsize=(WIDTH/25.4,HEIGHT/25.4),dpi=300,facecolor="white")
    def label(x,y,s,**kw):
        return fig.text(x/WIDTH,y/HEIGHT,s,**kw)
    def rect(k,x,y,title):
        ax=fig.add_axes([x/WIDTH,y/HEIGHT,70/WIDTH,45/HEIGHT],label=k)
        label(x-11,y+49,k,fontsize=10,fontweight="bold")
        label(x-6.3,y+49,title)
        return ax
    label(90,133,"Wind-matched  ·  700 hPa  ·  >16 d       108 cyclones  ·  115 events  ·  165 matched wind-bin pairs",
          ha="center")
    a=rect("a",16,76,"Dry APE")
    b=rect("b",105,76,"APE → KE conversion")
    c=rect("c",16,13,"Temperature anomaly")
    d=rect("d",105,13,"Temperature-anomaly RMS")
    x=np.array([0.,1.])
    for ax in [a,b,c]:
        ax.set_xlim(-.55,1.55)
        ax.set_xticks(x,[r+" km" for r in REGIONS[:2]])
    for ax,k,yl,top,ticks in [(a,"a","ΔAPE (J kg$^{-1}$)",7.5,[0,2,4,6]),
                              (b,"b","Δ conversion (10$^{-4}$ W kg$^{-1}$)",3.5,[0,1,2,3])]:
        y,l,h=values(panels[k][:2])
        ax.set(ylim=(0,top),yticks=ticks,ylabel=yl)
        ax.bar(x,y,width=.46,color=GREEN)
        ax.errorbar(x,y,yerr=errors(y,l,h),fmt="none",ecolor=INK,
                    capsize=3.3,elinewidth=1.1,capthick=1.0)
        tr=ax.get_xaxis_transform()
        ax.plot([0,0,1,1],[.795,.838,.838,.795],color=INK,lw=.8,transform=tr)
        ax.text(.5,.885,"Inner − outer: "+interval(panels[k][2]),ha="center",
                va="bottom",transform=tr)
    for stage,col,marker,dx in [("rise",GREEN,"o",.080),("decay",ORANGE,"s",-.080)]:
        y,l,h=values([r for r in panels["c"] if r["source_field"]==stage])
        c.errorbar(x+dx,y,yerr=errors(y,l,h),fmt=marker+"-",color=col,lw=1.3,ms=5.0,
                   capsize=3.0,elinewidth=.95,capthick=.95,label="Recovery" if stage=="rise" else "Decay")
    c.set(ylim=(.8,2.22),yticks=np.arange(.8,2.01,.3),ylabel="Low-frequency T′ (K)")
    c.legend(handles=[e.lines[0] for e in c.containers],labels=["Recovery","Decay"],loc="lower right",bbox_to_anchor=(1,1.069),ncol=2,borderaxespad=0,
             borderpad=0,handlelength=1.55,columnspacing=1.3,handletextpad=.45)
    c.text(.5,.925,"Δ(inner − outer): "+interval(panels["c"][-1])+" K",
           ha="center",va="center",transform=c.transAxes)
    radius=[r["radius_midpoint_km"] for r in panels["d"]]
    y,l,h=values(panels["d"])
    d.plot(radius,y,"o-",color=GREEN,lw=1.35,ms=4.7)
    if np.isfinite(l).all():
        d.errorbar(radius,y,yerr=errors(y,l,h),fmt="none",ecolor=INK,capsize=3)
    d.set(xlim=(0,800),xticks=np.arange(0,801,100),ylim=(0,.26),
          yticks=np.arange(0,.251,.05),xlabel="Radius (km)",ylabel="ΔRMS (K)")
    label(5,3.1,"Δ = Recovery − Decay     95% intervals")
    fig.canvas.draw()
    boxes=np.array([ax.get_window_extent().extents for ax in fig.axes])*25.4/fig.dpi
    for i,j in [(0,2),(1,3)]:
        np.testing.assert_allclose(boxes[i,::2],boxes[j,::2],atol=1e-8)
    for i,j in [(0,1),(2,3)]:
        np.testing.assert_allclose(boxes[i,1::2],boxes[j,1::2],atol=1e-8)
    png=out/"Figure_S11.png";pdf=out/"Figure_S11.pdf";tif=out/"Figure_S11.tiff"
    fig.savefig(png,dpi=DPI,facecolor="white",bbox_inches=None)
    fig.savefig(pdf,facecolor="white",bbox_inches=None,metadata={"CreationDate":None,"ModDate":None})
    with Image.open(png) as source:
        rgb=source.convert("RGB")
    rgb.save(png,dpi=(DPI,DPI),compress_level=6)
    rgb.save(tif,dpi=(DPI,DPI),compression="tiff_lzw")
    with Image.open(tif) as t:
        assert t.mode=="RGB" and t.tag_v2[259]==5 and t.tobytes()==rgb.tobytes()
    print(json.dumps(dict(canvas_mm=[WIDTH,HEIGHT],dpi=DPI,pixels=rgb.size,axes_mm=boxes.tolist(),
                          font_sha256=fonts,sha256={p.name:sha(p) for p in [png,tif,pdf]}),indent=2))
    plt.close(fig)


if __name__=="__main__":
    main()

