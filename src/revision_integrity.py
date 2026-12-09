"""Validate the lineage and protection records of a saved-scene transition."""


def verify_transition(before, after, authorized_id, source_hashes):
    transition = after.get("transition")
    if not isinstance(transition, dict):
        raise ValueError("Missing saved-scene transition record.")
    if (
        transition["parent_report_sha256"] != source_hashes["report.json"]
        or transition["parent_blend_sha256"] != source_hashes["scene.blend"]
    ):
        raise ValueError("Candidate parent hashes do not match the authorized source.")
    old = {o["id"]: o for o in before["objects"]}
    new = {o["id"]: o for o in after["objects"]}
    if set(old) != set(new) or authorized_id not in old:
        raise ValueError("Candidate object set changed.")
    protected = set(old) - {authorized_id}
    preserved = transition["unchanged_mesh_ids"]
    fingerprints = transition["before_mesh_fingerprints"]
    if not protected.issubset(preserved) or set(fingerprints) != set(old):
        raise ValueError("Missing protected-mesh evidence.")
    for name in protected:
        if new[name]["mesh_fingerprint"] != fingerprints[name]:
            raise ValueError(f"Protected mesh fingerprint mismatch: {name}")
    if after.get("topology_operation") is None:
        if authorized_id not in transition["attribute_edit_connectivity_preserved_ids"]:
            raise ValueError("Target connectivity was not preserved.")
        if new[authorized_id]["triangles"] != old[authorized_id]["triangles"]:
            raise ValueError("Attribute edit changed triangle count.")
    return {
        "parent_report_sha256": source_hashes["report.json"],
        "parent_blend_sha256": source_hashes["scene.blend"],
        "protected_mesh_fingerprints_unchanged": True,
        "protected_mesh_ids": sorted(protected),
        "protected_triangle_counts": {name: new[name]["triangles"] for name in sorted(protected)},
    }
