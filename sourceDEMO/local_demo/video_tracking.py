"""BoT-SORT without ReID; estimate unique confirmed IDs, not ground-truth counts."""
from collections import Counter
import numpy as np
from ultralytics.utils import YAML,IterableSimpleNamespace
from ultralytics.utils import ROOT as UL_ROOT
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT

MIN_TRACK_OBSERVATIONS=3

class VideoTracker:
    def __init__(self,fps,stride,names,confidence):
        args=YAML.load(UL_ROOT/'cfg/trackers/botsort.yaml')
        args.update(with_reid=False,track_high_thresh=max(.1,confidence),
                    track_low_thresh=min(.1,max(.1,confidence)/2),
                    new_track_thresh=max(.25,confidence))
        self.low_confidence=args['track_low_thresh']
        self.tracker=BOTSORT(IterableSimpleNamespace(**args),frame_rate=max(1,round(fps/stride)))
        self.names=names;self.confidence=confidence;self.observations={}

    def update(self,frame,detections,frame_index):
        detections=np.asarray(detections,dtype=np.float32).reshape(-1,6)
        tracks=self.tracker.update(Boxes(detections,frame.shape[:2]),frame)
        ids=[None]*len(detections)
        for track in tracks:
            index=int(track[-1]);track_id=int(track[4])
            if not 0<=index<len(detections):continue
            ids[index]=track_id
            if detections[index,4]<self.confidence:continue
            entry=self.observations.setdefault(track_id,dict(hits=0,last_frame=-1,classes=Counter()))
            if entry['last_frame']!=frame_index:
                entry['hits']+=1;entry['last_frame']=frame_index
                entry['classes'][int(detections[index,5])]+=1
        return ids

    def summary(self):
        counts=dict.fromkeys(self.names,0)
        for entry in self.observations.values():
            if entry['hits']>=MIN_TRACK_OBSERVATIONS:
                cls=entry['classes'].most_common(1)[0][0]
                counts[self.names[cls]]+=1
        return dict(tracking_enabled=True,tracker='BoT-SORT',reid=False,
                    track_min_observations=MIN_TRACK_OBSERVATIONS,
                    unique_tracks=sum(counts.values()),unique_counts=counts,
                    observed_track_ids=len(self.observations))
