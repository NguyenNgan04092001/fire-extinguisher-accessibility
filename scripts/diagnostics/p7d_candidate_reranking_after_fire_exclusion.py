#!/usr/bin/env python3
"""P7-D: controlled FastSAM candidate re-ranking after masking detected extinguishers.

Read-only experiment on an existing P7 image (TRAIN only). This is NOT a
validated improvement, and is NOT a physical-accessibility estimate. Does not
change the original model, P7 predictions, labels, or test split.

Run at project root:
  python scripts/diagnostics/p7d_candidate_reranking_after_fire_exclusion.py \
    --root . --image data/fire_accessibility_source/images/train/base_0017_S1.png

Comparison per detected extinguisher:
  baseline: exact P7 saved selected mask, unmodified
  posthoc:  P7 selected mask, erase pixels belonging to any detected fire
  reranked: re-score FastSAM candidate masks after excluding all detected fires;
            reject candidates that lose >50% of their area. This 50% is a
            heuristic hypothesis, NOT a validated threshold. No tuning on test.

IMPORTANT: Different extinguishers can *physically* obstruct access, so fire
exclusion implements the dataset's class-1 obstacle convention; it is not a
universal safety rule. The baseline candidate scoring is not an object-identity
check; it can select floors/background. Use this diagnostic accordingly.
"""
import argparse
import csv
import json
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path('.'))
    ap.add_argument('--image', type=Path,
                    default=Path('data/fire_accessibility_source/images/train/base_0017_S1.png'))
    ap.add_argument('--fastsam', type=Path, default=Path('FastSAM-s.pt'))
    ap.add_argument('--min-retained', type=float, default=0.50)
    ap.add_argument('--output', type=Path,
                    default=Path('results/diagnostics/p7d_fastsam_fire_exclusion_reranking'))
    return ap.parse_args()


def load_bool_mask(path, shape):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != shape:
        raise ValueError(f'Missing or wrong shape mask: {path} expected {shape}')
    return img > 0


def calc_r(obstacle, z1, z2, is_valid):
    n1 = int(z1.sum())
    if n1 == 0:
        raise ValueError('Z1 is empty')
    r1 = int((obstacle & z1).sum()) / n1
    if is_valid and int(z2.sum()) > 0:
        r2 = int((obstacle & z2).sum()) / int(z2.sum())
        return r1, r2, 0.7 * r1 + 0.3 * r2
    return r1, None, r1


def boolval(s):
    return str(s).strip().lower() in ('1','true','yes')


def score_candidates(candidate_masks, current_fire, exclude_fires, z1, z2,
                     min_retained=0.5):
    """Return scored cleaned candidates, independent of GT and source label.

    First apply original constraints on raw candidate size. Then remove all
    predicted fire pixels and reject masks predominantly made of fire.
    """
    h, w = current_fire.shape
    area_img = h * w
    zone_area = max(1, int(z1.sum()) + int(z2.sum()))
    fire_area = max(1, int(current_fire.sum()))
    candidates = []
    audit = []
    for i, raw in enumerate(candidate_masks):
        raw_area = int(raw.sum())
        if raw_area < 250 or raw_area / area_img > 0.35:
            continue
        # Preserve baseline's restriction against the active extinguisher.
        if int((raw & current_fire).sum()) / fire_area > 0.4:
            continue
        cleaned = raw & ~exclude_fires
        area = int(cleaned.sum())
        ratio = area / max(raw_area, 1)
        inter1 = int((cleaned & z1).sum())
        inter2 = int((cleaned & z2).sum())
        inter = inter1 + inter2
        specificity = inter / max(area, 1)
        coverage = inter / zone_area
        score = specificity * coverage
        accept = bool(area >= 250 and ratio >= min_retained and inter > 0)
        audit.append({'mask_id':i, 'raw_area':raw_area, 'clean_area':area,
                      'retained_fraction':ratio,'z1_pixels':inter1,
                      'z2_pixels':inter2,'score':score,'accepted':accept})
        if accept:
            candidates.append({'id':i,'score':score,'mask':cleaned,
                               'retained_fraction':ratio,'area':area})
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates, audit


def main():
    args = parse_args()
    import cv2
    import numpy as np
    from ultralytics import FastSAM
    root = args.root.expanduser().resolve()
    img_path = (args.image if args.image.is_absolute() else root/args.image).resolve()
    train_root = (root/'data/fire_accessibility_source/images/train').resolve()
    if not img_path.is_relative_to(train_root):
        raise ValueError('This exploratory script permits TRAIN source images only')
    if not img_path.is_file():
        raise FileNotFoundError(img_path)
    if not 0 < args.min_retained <= 1:
        raise ValueError('--min-retained must be in (0,1]')
    fp = (args.fastsam if args.fastsam.is_absolute() else root/args.fastsam).resolve()
    if not fp.is_file():
        raise FileNotFoundError(fp)
    src = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if src is None:
        raise RuntimeError('Unreadable image: '+str(img_path))
    h,w=src.shape[:2]
    shape=(h,w)
    p7dir=root/'results/diagnostics/p7_multi_instance_r'/img_path.stem
    if not (p7dir/'instances.csv').is_file():
        raise FileNotFoundError('Run P7 on this image first: '+str(p7dir/'instances.csv'))
    with (p7dir/'instances.csv').open(newline='', encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if len(rows)<2:
        raise ValueError('For P7-D select an image with >=2 P7 detections')
    fire_masks={}
    for r in rows:
        fid=int(r['instance_id'])
        fire_masks[fid]=load_bool_mask(p7dir/f'fire_{fid:02d}'/'fire_mask.png',shape)
    all_fires=np.logical_or.reduce(list(fire_masks.values()))
    # FastSAM only once per image. Same configuration as original function.
    model=FastSAM(str(fp))
    res=model(str(img_path),device='cpu',retina_masks=True,imgsz=1024,conf=0.25,iou=0.9,verbose=False)[0]
    all_candidates=[]
    if res.masks is not None:
        for poly in res.masks.xy:
            mask=np.zeros(shape,np.uint8)
            pts=np.asarray(poly,dtype=np.int32)
            if len(pts)>=3:
                cv2.fillPoly(mask,[pts],1)
            all_candidates.append(mask.astype(bool))
    out=(args.output if args.output.is_absolute() else root/args.output)/img_path.stem
    out.mkdir(parents=True,exist_ok=True)
    out_rows=[]
    all_audits=[]
    panels=[]
    for rec in rows:
        fid=int(rec['instance_id'])
        idir=p7dir/f'fire_{fid:02d}'
        fire=fire_masks[fid]
        z1=load_bool_mask(idir/'z1_mask.png',shape)
        z2=load_bool_mask(idir/'z2_mask.png',shape)
        valid=boolval(rec['z2_valid'])
        baseline=load_bool_mask(idir/'selected_obstacle_mask.png',shape)
        posthoc=baseline & ~all_fires
        selection, audit=score_candidates(all_candidates,fire,all_fires,z1,z2,args.min_retained)
        best=selection[0] if selection else None
        rerank=best['mask'] if best else np.zeros(shape,dtype=bool)
        _,_,r_base=calc_r(baseline,z1,z2,valid)
        _,_,r_post=calc_r(posthoc,z1,z2,valid)
        _,_,r_re=calc_r(rerank,z1,z2,valid)
        if abs(r_base-float(rec['r']))>1e-6:
            raise RuntimeError(f'P7 baseline r mismatch for fire {fid}')
        selected_id=rec.get('fastsam_mask_id','').strip()
        base_mask_recovered=(int(selected_id)<len(all_candidates) and
                             np.array_equal(baseline,all_candidates[int(selected_id)])) if selected_id else False
        result={'p7_fire_id':fid,'r_baseline':r_base,'r_posthoc':r_post,
                'r_reranked':r_re,'p7_original_mask_id':selected_id,
                'original_mask_reproduced':base_mask_recovered,
                'reranked_mask_id':best['id'] if best else None,
                'reranked_score':best['score'] if best else None,
                'candidate_count_total':len(all_candidates),
                'candidate_count_accepted':len(selection),
                'baseline_candidate_fire_pixels_removed':int((baseline & all_fires).sum()),
                'reranked_selected_pixels':int(rerank.sum())}
        out_rows.append(result)
        for a in audit:
            all_audits.append({'p7_fire_id':fid,**a})
        for mask,label,val in ((baseline,'P7 single',r_base),(posthoc,'After exclusion',r_post),
                               (rerank,'Reranked',r_re)):
            vis=src.copy()
            vis[mask]=(0.55*vis[mask]+0.45*np.array([255,0,255])).astype(np.uint8)
            vis[fire]=(0.55*vis[fire]+0.45*np.array([0,255,0])).astype(np.uint8)
            cv2.putText(vis,f'Fire {fid} {label}: r={val:.3f}',(8,26),
                        cv2.FONT_HERSHEY_SIMPLEX,0.50,(255,255,255),2,cv2.LINE_AA)
            panels.append(vis)
        print(f'P7 Fire {fid}: baseline={r_base:.3f}, posthoc={r_post:.3f}, '
              f'reranked={r_re:.3f} (FastSAM ID={result["reranked_mask_id"]}, '
              f'accepted={len(selection)})')
    def savecsv(path, data):
        if not data:
            return
        with path.open('w',newline='',encoding='utf-8') as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
    savecsv(out/'per_instance.csv',out_rows)
    savecsv(out/'candidate_audit.csv',all_audits)
    # 3 horizontal panels per extinguisher, vertically stacked for multiple detections.
    grid=np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels),3)])
    cv2.imwrite(str(out/'comparison.jpg'),grid)
    summary={
        'scope':'exploratory TRAIN only, no test or validation, no end-to-end claim',
        'image':img_path.name,'n_detected_fires':len(rows),
        'fastsam_candidate_masks':len(all_candidates),'min_retained_fraction':args.min_retained,
        'per_fire':out_rows,
        'caution':'Other extinguishers can physically obstruct access; excluding them reflects current class-1 labeling convention only. A low r does not imply safety. No tuning on a single train image.'
    }
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Saved: '+str(out))

if __name__=='__main__':
    main()
