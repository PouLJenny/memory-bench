"""Publish the recorded evaluation environment in CSV and Markdown."""

from datetime import datetime

from . import environment, method_names


REASONS = {
    "not_applicable": "不适用",
    "not_public": "服务商未公开",
    "probe_unavailable": "未采集",
    "distribution_missing": "找不到安装包元数据",
    "source_mismatch": "安装包与导入来源无法对应",
    "no_source_commit": "安装包无源码提交记录",
    "source_unreadable": "源码提交或工作树状态读取失败",
    "unsafe_repository": "git 因目录属主与当前用户不同而拒绝读取（safe.directory）",
    "credential_missing": "未设置认证环境变量",
    "model_not_configured": "角色未配置模型",
    "artifact_not_found": "找不到选定的版本文件或程序",
    "timeout": "探测超时",
    "driver_unavailable": "探测驱动未安装",
    "service_unreachable": "服务版本无法读取",
    "probe_not_registered": "适配器未提供探测",
    "invalid_probe": "探测执行失败",
    "source_version_unreadable": "无可读的源码自报版本",
    "dsn_unusable": "连接串无法使用，未连接",
    "sslmode_unsupported": "探测无法等价执行 TLS 主机校验，未连接",
    "dsn_has_credentials": "连接串含凭证，未传入探测，未连接",
    "record_unreadable": "部署记录无法读取",
    "record_field_missing": "部署记录缺该字段或格式不符",
}
WARNINGS = {
    "upstream_mismatch_package": "upstream 包名不一致",
    "upstream_mismatch_version": "upstream 安装版本不一致",
    "upstream_mismatch_commit": "upstream 提交不一致",
    "upstream_mismatch_patches": "upstream 补丁不一致",
    "upstream_unverified": "upstream 部分字段无法核对",
}
MODEL_COLUMNS = dict(zip(environment.MODEL_FIELDS, ("Memory Model", "Embedding Model", "Reranker Model",
                                                    "Reader Model", "Judge Model", "Native Reader Model")))
MODEL_STAGES = {"answer": "统一作答", "judge_primary": "统一评分", "judge_secondary": "统一评分",
                "judge_native": "原生评分", "native_answer": "原生作答", "recall": "召回", "build": "维护",
                "restore": "恢复", "source_lookup": "来源补查"}
SOURCES = {"installed_metadata": "安装包", "runtime_library": "运行库", "installed_pg0_artifact": "pg0 安装文件",
           "service": "服务", "deployment_record": "部署记录", "source_literal": "源码自报", "source_project": "源码项目元数据"}


def _reason(code):
    """What a cell says; why an adapter has no probe is a note."""
    return "未采集" if code == "probe_not_registered" else REASONS.get(code, "未采集")


def _join(items):
    return "；".join(dict.fromkeys(item for item in items if item))


def _model_rows(value):
    return value if isinstance(value, list) else [value]


def _date(value):
    if isinstance(value, str) and len(value) <= 35:
        try:
            if datetime.fromisoformat(value).tzinfo is not None:
                return value
        except ValueError:
            pass
    return None


def _model_text(item, name, observed_local):
    model = name(item.get("model"))
    if not model:
        return _reason(item.get("reason"))

    if model in observed_local or model.rsplit("/", 1)[-1] in observed_local:
        model += "（明细已见）"
    if dimensions := item.get("dimensions"):
        source = "模型文件" if item.get("dimensions_source") == "model_file" else "配置"
        model += f"（{source} {dimensions} 维）"
    return model


def _append_note(notes, field, reason):
    if reason == "probe_not_registered":
        notes.append(REASONS[reason])  # once: _join leaves out repeats
    elif reason and reason not in ("not_applicable", "not_public"):
        notes.append(f"{field}：{_reason(reason)}")


def _options(values, name):
    return _join(f"{name(k)}={name(v) if isinstance(v, str) else v}" for k, v in values.items()
                 if type(v) in (bool, int, float, str))


def _snapshot_cells(snapshot, name, observed_local):
    software, storage = snapshot.get("software", []), snapshot.get("storage", [])
    default = snapshot.get("availability") or snapshot.get("probe_status") or "probe_unavailable"
    cells, notes = {}, []
    cells["Version"] = _join(name(item.get("version")) or _reason(item.get("missing", {}).get("version"))
                             for item in software) or _reason(default)
    cells["Git Commit"] = _join(name(item.get("commit")) for item in software)
    if not software:
        _append_note(notes, "Version / Git Commit", default)
        if default == "not_public":
            notes.append("服务商未公开源码提交")
    dirty, patches = [], []
    for item in software:
        package, version = name(item.get("package")), name(item.get("version"))
        if item.get("reported_version") and item.get("reported_version") != item.get("version"):
            reported = name(item["reported_version"])
            if version:
                notes.append(f"{package} 安装版本 {version}，{SOURCES.get(item.get('reported_version_source'), '源码自报')} {reported}")
            else:
                notes.append(f"{package} 源码自报 {reported}")
        for field, reason in item.get("missing", {}).items():
            _append_note(notes, f"{package or '源码'} {field}", reason)
        if item.get("dirty") is not None:
            dirty.append(f"是（{name(item.get('diff_sha256'))}）" if item["dirty"] else "否")
        patches.extend(name(patch.get("name")) for patch in item.get("patches", []))
        if patch_digest := name(item.get("patch_digest")):
            notes.append(f"{package} 补丁内容摘要 {patch_digest}")
    cells["Dirty"], cells["Patches"] = _join(dirty), _join(patches)
    stores = []
    for item in storage:
        backend = name(item.get("name"))
        if version := name(item.get("version")):
            stores.append(f"{backend} {version}（{SOURCES.get(item.get('source'), '已观测')}）")
        elif item.get("reason") == "not_applicable":
            stores.append(backend)
        else:
            stores.append(f"{backend}（{_reason(item.get('reason'))}）")
    cells["Storage Backend"] = _join(stores) or _reason(default)
    _append_note(notes, "Storage Backend", default if not storage else None)
    settings = []
    for key, column in MODEL_COLUMNS.items():
        models = _model_rows(snapshot.get("models", {}).get(key, {"reason": default}))
        cells[column] = _join(_model_text(item, name, observed_local) for item in models)
        for item in models:
            _append_note(notes, column, item.get("reason"))
            if item.get("source") == "role_config":
                temperature = item.get("temperature")
                settings.append(f"{column} {name(item.get('model'))}：temperature="
                                f"{temperature if temperature is not None else '未设置'}，"
                                f"reasoning_effort={name(item.get('reasoning_effort')) or '未设置'}")
    cells["Model Settings"] = _join(settings)
    cells["Notes"] = _join([*notes, _options(snapshot.get("options", {}), name)])
    return cells


def _by_launch(cells, field):
    values = [row.get(field, "") for row in cells]
    if len(set(values)) == 1:
        return values[0]
    # A launch with nothing to remark, or nothing changed to tell of, has not failed to collect anything.
    silent = field in ("Notes", "Dirty")
    return _join(f"启动 {index}：{value or '未采集'}" for index, value in enumerate(values, 1) if value or not silent)


def _reported(run, name):
    requests, local = {}, set()
    if run.trace is None:
        return "", local
    for request in run.trace.requests.values():
        fields = request.fields
        actual = name(fields.get("response_model"))
        if not actual:
            continue
        stage_id = fields.get("stage_id")
        stage = run.trace.stages.get(stage_id) if isinstance(stage_id, str) else None
        kind = stage.fields.get("kind") if stage is not None else None
        if not isinstance(kind, str):
            kind = None
        role = name(fields.get("role")) or "未知角色"
        sent = name(fields.get("model"))
        key = f"{MODEL_STAGES.get(kind, '未归属')} {role}"
        requests.setdefault(key, set()).add(f"{sent} → {actual}" if sent and sent != actual else actual)
    for item in run.trace.local_models.values():
        if item.get("status") == "ok":
            raw = item.get("model")
            if isinstance(raw, str):
                local.add(name(environment.local_model(raw).get("model")))
    return _join(f"{key}：{'、'.join(sorted(models))}" for key, models in sorted(requests.items())), local


def _incomplete(snapshot):
    """Whether something that applies and is published somewhere was not collected."""
    expected = (None, "not_applicable", "not_public")
    software = snapshot.get("software", [])
    if not software and snapshot.get("availability") not in ("not_applicable", "not_public"):
        return True
    reasons = [item.get("missing", {}).get(field) for item in software
               for field in ("version", "commit", "patches", "patch_digest")]
    reasons += [item.get("reason") for item in snapshot.get("storage", [])]
    reasons += [item.get("reason") for value in snapshot.get("models", {}).values() for item in _model_rows(value)]
    return any(reason not in expected for reason in reasons)


def environment_row(run, run_id, name):
    """The row of one run. A recorded environment that cannot be read is said so; it never stops the export."""
    try:
        return _row(run, run_id, name)
    except Exception:
        method = run.manifest.get("method")
        row = dict.fromkeys(environment.COLUMNS, "")
        row.update({"Run ID": run_id, "Status": "环境快照损坏，无法读取",
                    "Framework": method_names.DISPLAY.get(method, name(method)) if isinstance(method, str) else None})
        return row


def _row(run, run_id, name):
    manifest = run.manifest
    method = manifest.get("method")
    framework = method_names.DISPLAY.get(method, name(method)) if isinstance(method, str) else None
    env = manifest.get("environment")
    row = dict.fromkeys(environment.COLUMNS, "")
    row.update({"Run ID": run_id, "Framework": framework})
    launches = environment.snapshots(manifest)
    if not launches and env not in (None, {}, []):
        raise ValueError("unreadable environment record")
    if not launches:
        row["Status"] = "未采集（此运行无环境快照）"
        return row
    if not all(map(environment.snapshot_ok, launches)):
        raise ValueError("damaged environment snapshot")

    reported, local = _reported(run, name)
    cells = [_snapshot_cells(snapshot, name, local) for snapshot in launches]
    for field in cells[0]:
        row[field] = _by_launch(cells, field)
    first = _date(manifest.get("started_at") if env.get("prior_unrecorded") else launches[0].get("started_at"))
    end = _date(launches[-1].get("ended_at"))
    row["Evaluation Date"] = (f"{first or ''} 至 {end or ''}"
                              if len(launches) > 1 or env.get("prior_unrecorded") else first)
    row["Reported Models"] = reported
    statuses = []
    if env.get("mixed"):
        statuses.append("环境混用")
    if env.get("prior_unrecorded"):
        statuses.append("续跑前未采集")
    for snapshot in launches:
        if status := snapshot.get("probe_status"):
            statuses.append(_reason(status))
        statuses.extend(WARNINGS.get(warning, "环境核对未完成") for warning in snapshot.get("warnings", []))
    if any(_incomplete(snapshot) and not snapshot.get("probe_status") for snapshot in launches):
        statuses.append("部分字段未采集")  # next to a warning, not hidden by it
    row["Status"] = _join(statuses) or "已记录"
    return row


def markdown(rows):
    def cell(value):
        return str(value or "").replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")

    def line(values):
        return "| " + " | ".join(map(cell, values)) + " |"

    columns = environment.COLUMNS
    return "\n".join([line(columns), line(["---"] * len(columns)),
                      *(line(row[column] for column in columns) for row in rows)]) + "\n"
