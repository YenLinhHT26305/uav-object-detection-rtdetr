"""Numeric teaching views derived from CPU hooks; never modify weights or claim new AP."""
import numpy as np
from sahi.slicing import get_slice_bboxes
from research import catalog
from runtime import grid_response


def channel_index(private,requested):
    if requested!=-1:return requested
    if 'auto_channel' not in private:
        private['auto_channel']=int(private['features']['highpass'].std(axis=(1,2)).argmax())
    return private['auto_channel']


def grid(value):return grid_response(value,list(value.shape),'activation')


def hf_view(private,channel=-1,amount=1.):
    channel=channel_index(private,channel);f=private['features']
    x=f['down'][channel];low=f['lowpass'][channel];high=f['highpass'][channel];detail=f['detail'][channel]
    alpha=private['alpha']
    trained=x+alpha*detail
    error=float(np.abs(trained-f['hf'][channel]).max())
    np.testing.assert_allclose(trained,f['hf'][channel],rtol=1e-5,atol=2e-6)
    out=x+np.float32(amount*alpha)*detail
    return dict(channel=channel,alpha=alpha,amount=amount,effective_alpha=amount*alpha,replay_only=True,device='cpu',
        maps={k:grid(v) for k,v in dict(input=x,lowpass=low,highpass=high,detail=detail,output=out).items()},
        metrics=dict(highpass_rms=float(np.sqrt(np.mean(high**2))),delta_rms=float(np.sqrt(np.mean((out-x)**2)))),
        checks=[dict(name='HF ở hệ số đã học khớp tensor hook',passed=True,max_error=error)])


def coord_view(private,channel=-1,gate='both',row=40,col=40):
    channel=channel_index(private,channel);f=private['features'];x=f['hf'][channel]
    ah=f['gate_h'][channel,:,0];aw=f['gate_w'][channel,0,:]
    joint=ah[:,None]*aw[None,:]
    gates={'none':np.ones_like(x),'h':np.broadcast_to(ah[:,None],x.shape),'w':np.broadcast_to(aw[None,:],x.shape),'both':joint}
    # Preserve the original multiplication order for the trained both-gate result.
    trained=(x*ah[:,None])*aw[None,:]
    error=float(np.abs(trained-f['att'][channel]).max())
    np.testing.assert_allclose(trained,f['att'][channel],rtol=1e-5,atol=2e-6)
    out=trained if gate=='both' else x*gates[gate]
    return dict(channel=channel,gate=gate,device='cpu',replay_only=True,maps=dict(input=grid(x),gate=grid(gates[gate]),output=grid(out)),
        gate_h=ah.astype(float).tolist(),gate_w=aw.astype(float).tolist(),
        point=dict(row=row,col=col,h=float(ah[row]),w=float(aw[col]),joint=float(joint[row,col]),active=float(gates[gate][row,col]),
            before=float(x[row,col]),after=float(out[row,col])),
        checks=[dict(name='Hai gate đã học khớp tensor CoordAtt hook',passed=True,max_error=error)])


def residual_view(private,channel=-1,multiplier=1.):
    channel=channel_index(private,channel)
    x=private['p3'][channel];branch=private['fuse'][channel];gamma=private['gamma']
    residual=np.float32(gamma*multiplier)*branch;out=x+residual
    base_norm=float(np.linalg.norm(x));branch_norm=float(np.linalg.norm(residual))
    return dict(channel=channel,gamma=gamma,effective_gamma=gamma*multiplier,multiplier=multiplier,device='cpu',replay_only=True,
        maps=dict(input=grid(x),branch=grid(branch),residual=grid(residual),output=grid(out)),
        metrics=dict(residual_to_p3=branch_norm/base_norm if base_norm else None,max_change=float(np.abs(residual).max())),
        checks=[dict(name='Hệ số 0 trả đúng P3_proj của checkpoint SOEP',passed=bool(np.array_equal(x+np.float32(0)*branch,x)))])


def trial_plan(width,height,model,tile_size,overlap,merge_iou):
    study=catalog()['studies'][model];selected=study['selection'];cfg=selected['config']
    rects=get_slice_bboxes(height,width,slice_height=tile_size,slice_width=tile_size,
        overlap_height_ratio=overlap,overlap_width_ratio=overlap,auto_slice_resolution=False)
    matches=[t for t in study['trials'] if t['tile_size']==tile_size and t['overlap']==overlap and t['merge_iou']==merge_iou]
    name=f'sahi_t{tile_size}_o{round(overlap*100):02d}_i{round(merge_iou*100):02d}'
    validation=next((v['score'] for v in study['validation'] if v['name']==name),None)
    return dict(width=width,height=height,rects=rects,tiles=len(rects),calls=len(rects)+(len(rects)>1),fi_executed=len(rects)>1,
        config=dict(tile_size=tile_size,overlap=overlap,merge_iou=merge_iou),trials=matches,
        subset_score=matches[0]['score'] if matches else None,validation_score=validation,
        shortlisted=any(s['name']==name for s in selected['shortlist']),
        selected=all(cfg[k]==v for k,v in dict(tile_size=tile_size,overlap=overlap,merge_iou=merge_iou).items()),
        geometry_only=True,score_source=study['source']+'/optuna_trials.csv')
