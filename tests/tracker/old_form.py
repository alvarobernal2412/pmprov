"""Test helper: a tracker that records like 0.11 (stand-in rows for untouched artifacts, no state -> version rows)."""
from models import ArtifactState
from tracker import runtime as runtime_module

ALIAS = "application/x-pmprov-ui-alias+json"


def _link_as_before_0_12(self, output_state_id, touched_artifact_id=None):
    """`RuntimeTracker._link_untouched_artifacts` as it was in 0.11 (removed since: stands in for the old tracker)."""
    for artifact_id, latest_state_id in list(self._artifact_id_to_latest_state.items()):
        if artifact_id == touched_artifact_id or (
            isinstance(touched_artifact_id, (set, frozenset)) and artifact_id in touched_artifact_id
        ):
            continue
        alias_path = self.storage.save_artifact(output_state_id, None, kind="artifact_alias",
                                                parent_artifact_state_id=latest_state_id)
        checksum_hex, size_bytes = runtime_module._checksum_and_size(alias_path)
        alias_state = ArtifactState(
            artifact_state_id=runtime_module._uid(), artifact_id=artifact_id, analysis_state_id=output_state_id,
            mime_type=ALIAS, checksum=f"sha256:{checksum_hex}", content_ref=alias_path, size_bytes=size_bytes,
        )
        self.storage.save_artifact_records_async(None, alias_state, self._history.history_id)
        self._artifact_id_to_latest_state[artifact_id] = alias_state.artifact_state_id


def record_like_0_11(tracker, monkeypatch):
    """Make *tracker* write what 0.11 wrote. ``tracker.write_mapping`` keeps the real mapping writer."""
    tracker._artifact_id_to_latest_state = {}
    build = tracker._build_artifact_records

    def build_and_remember(*args, **kwargs):
        records = build(*args, **kwargs)
        state = records["artifact_state_obj"]
        tracker._artifact_id_to_latest_state[state.artifact_id] = state.artifact_state_id
        return records

    tracker.write_mapping = tracker.storage.save_state_artifacts_async
    monkeypatch.setattr(tracker, "_build_artifact_records", build_and_remember)
    monkeypatch.setattr(tracker.storage, "save_state_artifacts_async",
                        lambda state_id, mapping: _link_as_before_0_12(tracker, state_id, set(tracker._created)))
    return tracker
