"""Natural-language access to the same instance ranking used by the segmentation page."""
import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from agents import function_tool
import streamlit as st

from .instance_regressions import ARCHIVE, LIVE, CATEGORIES, scan_cases
from .local_inference import CHECKPOINTS
from .nuscenes_lidarseg import DEFAULT_ROOT
from .paired_predictions import BASELINE, RANGEPROTO
from .validation_predictions import RUNS


def instance_case_tool(page):
    @function_tool
    async def find_instance_recall_drops(scenes: list[str] | None = None, reference: str | None = None,
                                         candidate: str | None = None,
                                         categories: list[Literal["pedestrian","bicycle"]] | None = None,
                                         radius_m: float | None = None, minimum_frames: int | None = None,
                                         protocol: Literal["archive","gpu"] | None = None, rank: int | None = None,
                                         open_case: bool = True, play_clip: bool = False) -> dict:
        """Rank same-instance semantic recall drops in consecutive nuScenes frames. Select a ranked clip
        to highlight A-correct/B-wrong points on gray and seek its worst frame. play_clip plays ±2 frames.
        Omit filters to reuse the selection; use rank for a follow-up. Reads existing predictions.
        """
        from .lidarseg_view import index_for
        old = st.session_state.get("instance_case_settings",{})
        # In a paired comparison the visible A/B choice takes precedence over an older search.
        if page and page.get("reference") and page.get("candidate"):
            old = {**old, "reference":page["reference"], "candidate":page["candidate"]}
            if page.get("scene") and not page.get("selected"):
                old["selected"] = [page["scene"]]
            if page.get("protocol"):
                old["protocol"] = LIVE if "单视图" in page["protocol"] else ARCHIVE
        scope = scenes if scenes is not None else old.get("selected") or ([page["scene"]] if page and page.get("scene") else [])
        mode = {"archive":ARCHIVE,"gpu":LIVE}.get(protocol,old.get("protocol",ARCHIVE))
        options = list(RUNS if mode==ARCHIVE else CHECKPOINTS)
        def resolve(text):
            if text in options:
                return text
            if text.lower() in ("baseline","rangeproto"):
                return {"baseline":BASELINE,"rangeproto":RANGEPROTO}[text.lower()]
            return text
        settings = dict(selected=scope,reference=resolve(reference or old.get("reference",BASELINE)),
                        candidate=resolve(candidate or old.get("candidate",RANGEPROTO)),protocol=mode,
                        categories=categories if categories is not None else old.get("categories", list(CATEGORIES)),
                        radius=radius_m if radius_m is not None else old.get("radius",30.),
                        minimum=minimum_frames if minimum_frames is not None else old.get("minimum",3))
        try:
            root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
            series,_ = index_for(root)
            report = scan_cases(root,series,**settings)
        except (OSError,ValueError,KeyError) as error:
            return {"error":str(error),"model_options":options}
        cases = report["cases"]
        summary = dict(settings=settings,total_frames=report["total"],paired_frames=report["ready"],
                       missing_frames=len(report["missing"]),eligible_instances=report["instances"],case_count=len(cases),
                       ranking=[{k:v for k,v in c.items() if k!="frames"} for c in cases[:20]])
        if rank is None:
            active = st.session_state.get("instance_case_data", {})
            rank = st.session_state.get("ic_rank", 1) if active.get("settings") == settings else 1
        if rank < 1 or (cases and rank>len(cases)):
            return {**summary,"error":"所选排名超出范围。"}
        if cases:
            case = cases[rank-1]
            summary.update(selected_rank=rank,case=case,replay_frames=[
                max(1,case["worst"]-2),min(len(series[case["scene"]]),case["worst"]+2)])
        st.session_state["instance_case_settings"] = settings
        if open_case:
            st.session_state["instance_case_data"] = dict(settings=settings,result=report)
            st.session_state["instance_case_route"] = {"settings":settings,"play":bool(play_clip and cases)}
            st.session_state["ic_revision"] = uuid4().hex
            st.session_state["ic_rank"] = rank
            st.session_state["requested_workspace"] = "segmentation"
        return summary
    return find_instance_recall_drops
