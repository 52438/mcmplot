/* mcmplot 图型工作台 —— 前端逻辑。
 *
 * 约定：
 *  - Base URL 与 API Key 从 window 注入（部署时由服务端模板替换），
 *    不在代码里硬编码任何后端地址。
 *  - 错误一律走统一出口：4xx 显示服务端给的可执行中文消息，
 *    5xx 显示"服务内部错误"并提示查看服务端日志，不暴露堆栈。
 *  - 每次请求带 X-Request-ID，前端生成便于前后端对账。
 */
(function () {
  "use strict";

  var BASE = window.MCMPLOT_API_BASE || "";
  var API_KEY = window.MCMPLOT_API_KEY || "";

  var state = {
    sessionId: null,
    profile: null,
    overrides: {},
    recs: [],
    active: null,
    intents: [],
    roleEdits: {}
  };

  // ---------- DOM ----------
  var $ = function (id) { return document.getElementById(id); };
  var fileInput = $("fileInput");
  var fileHint = $("fileHint");
  var profileBlock = $("profileBlock");
  var profileBody = $("profileBody");
  var timeCandidateBox = $("timeCandidateBox");
  var intentBlock = $("intentBlock");
  var intentSelect = $("intentSelect");
  var intentHint = $("intentHint");
  var recList = $("recList");
  var recCount = $("recCount");
  var previewBox = $("previewBox");
  var toast = $("toast");
  var serverMeta = $("serverMeta");

  // ---------- 工具 ----------
  function reqId() {
    return "w-" + Math.random().toString(36).slice(2, 10);
  }

  function headers(extra) {
    var h = { "X-Request-ID": reqId() };
    if (API_KEY) { h["X-API-Key"] = API_KEY; }
    if (extra) {
      Object.keys(extra).forEach(function (k) { h[k] = extra[k]; });
    }
    return h;
  }

  function showToast(msg, kind) {
    toast.textContent = msg;
    toast.className = "toast" + (kind ? " " + kind : "");
    toast.hidden = false;
    clearTimeout(showToast._t);
    showToast._t = setTimeout(function () { toast.hidden = true; }, 5200);
  }

  /** 统一错误出口：服务端消息优先，因为它带阈值与可执行下一步。 */
  function handleError(err, fallback) {
    var msg = fallback || "请求失败";
    if (err && err.payload && err.payload.error && err.payload.error.message) {
      msg = err.payload.error.message;
    } else if (err && err.message) {
      msg = err.message;
    }
    showToast(msg, "err");
    return msg;
  }

  function api(path, opts) {
    opts = opts || {};
    var init = { method: opts.method || "GET", headers: headers(opts.headers) };
    if (opts.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    if (opts.form) { init.body = opts.form; delete init.headers["Content-Type"]; }
    return fetch(BASE + path, init).then(function (res) {
      var ct = res.headers.get("content-type") || "";
      if (ct.indexOf("application/json") >= 0) {
        return res.json().then(function (data) {
          if (!res.ok) {
            var e = new Error("HTTP " + res.status);
            e.status = res.status; e.payload = data;
            throw e;
          }
          return data;
        });
      }
      if (!res.ok) {
        var e2 = new Error("HTTP " + res.status);
        e2.status = res.status; throw e2;
      }
      return res;
    });
  }

  function esc(s) {
    return String(s === undefined || s === null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // ---------- 1. 上传 ----------
  fileInput.addEventListener("change", function () {
    var f = fileInput.files && fileInput.files[0];
    if (!f) { return; }
    fileHint.textContent = "正在上传 " + f.name + " …";
    var form = new FormData();
    form.append("file", f);
    api("/api/sessions", { method: "POST", form: form })
      .then(function (data) {
        state.sessionId = data.session_id;
        state.profile = data.profile;
        state.overrides = {};
        fileHint.textContent = "已上传 " + f.name + "（" +
          data.profile.n_rows + " 行 × " + data.profile.n_cols + " 列）";
        renderProfile();
        loadIntents();
      })
      .catch(function (err) {
        fileHint.textContent = "上传失败";
        handleError(err, "上传失败，请确认文件是 CSV 格式");
      });
  });

  // ---------- 2. 画像 ----------
  function renderProfile() {
    var p = state.profile;
    profileBlock.hidden = false;
    var html = '<dl class="kv">';
    html += "<dt>规模</dt><dd>" + p.n_rows + " 行 × " + p.n_cols + " 列</dd>";
    if (p.lon && p.lat) {
      html += "<dt>坐标</dt><dd>" + esc(p.lon) + " / " + esc(p.lat) + "</dd>";
    }
    html += "</dl>";
    ["numeric", "categorical", "datetime"].forEach(function (key) {
      var label = { numeric: "数值列", categorical: "类别列", datetime: "时间列" }[key];
      var cls = { numeric: "num", categorical: "cat", datetime: "dt" }[key];
      var cols = p[key] || [];
      if (!cols.length) { return; }
      html += '<div style="margin-top:8px"><span class="tag ' + cls + '">' +
        label + "</span>";
      cols.forEach(function (c) {
        html += '<span class="tag ' + cls + '">' + esc(c) + "</span>";
      });
      html += "</div>";
    });
    profileBody.innerHTML = html;
    checkTimeCandidates();
  }

  function checkTimeCandidates() {
    api("/api/sessions/" + state.sessionId + "/time_candidates")
      .then(function (data) {
        var cands = data.candidates || [];
        if (!cands.length) { timeCandidateBox.hidden = true; return; }
        var html = '<div class="notice"><strong>发现疑似时间轴的列</strong>' +
          "<div>这些列像年份/月份，但推荐器会当成数值指标。可指定后重新推荐：</div>";
        cands.forEach(function (c) {
          html += '<div style="margin-top:6px"><span class="tag dt">' +
            esc(c.column) + "</span> " + esc(c.kind) + " " +
            esc((c.values || []).join(", ")) +
            ' <button type="button" data-col="' + esc(c.column) + '">按时间轴处理</button></div>';
        });
        html += "</div>";
        timeCandidateBox.innerHTML = html;
        timeCandidateBox.hidden = false;
        timeCandidateBox.querySelectorAll("button[data-col]").forEach(function (b) {
          b.addEventListener("click", function () {
            state.overrides[b.getAttribute("data-col")] = "datetime";
            doRecommend();
            showToast("已把 " + b.getAttribute("data-col") + " 按时间轴处理", "ok");
          });
        });
      })
      .catch(function () { timeCandidateBox.hidden = true; });
  }

  // ---------- 3. 意图 ----------
  function loadIntents() {
    api("/api/intents").then(function (list) {
      state.intents = list;
      intentBlock.hidden = false;
      intentSelect.innerHTML = list.map(function (it) {
        return '<option value="' + esc(it.name) + '">' + esc(it.name) +
          "</option>";
      }).join("");
      onIntentChange();
    }).catch(function (err) {
      handleError(err, "无法加载分析意图");
    });
  }

  intentSelect.addEventListener("change", onIntentChange);

  function onIntentChange() {
    var it = state.intents.find(function (x) {
      return x.name === intentSelect.value;
    });
    intentHint.textContent = it
      ? ("可考虑：" + (it.charts || []).slice(0, 8).join("、"))
      : "";
    doRecommend();
  }

  // ---------- 4. 推荐 ----------
  function doRecommend() {
    if (!state.sessionId) { return; }
    var intent = intentSelect.value;
    recList.innerHTML = '<p class="empty">正在推荐…</p>';
    var body = {};
    if (Object.keys(state.overrides).length) { body.overrides = state.overrides; }
    api("/api/sessions/" + state.sessionId + "/recommend?intent=" +
        encodeURIComponent(intent) + "&top=6",
        { method: "POST", body: body })
      .then(function (data) {
        state.recs = data.recommendations || [];
        recCount.textContent = state.recs.length ? state.recs.length + " 个" : "";
        if (!state.recs.length) {
          recList.innerHTML = '<p class="empty">该意图下没有匹配的图型，换个意图试试。</p>';
          return;
        }
        recList.innerHTML = state.recs.map(function (r, i) {
          var roles = Object.keys(r.roles || {}).map(function (k) {
            var v = r.roles[k];
            return '<span class="tag">' + esc(k) + "=" +
              esc(Array.isArray(v) ? v.join("/") : v) + "</span>";
          }).join("");
          return '<div class="rec" data-i="' + i + '">' +
            '<div class="rec-top"><span class="rec-name">' + esc(r.name) +
            '</span><span class="rec-score">' + r.score + "</span></div>" +
            '<div class="rec-reason">' + esc(r.reason) + "</div>" +
            (roles ? '<div class="rec-roles">' + roles + "</div>" : "") +
            '<div class="role-editor" data-i="' + i + '" hidden></div>' +
            '<button type="button" class="edit-roles" data-i="' + i + '">调整坐标轴 / 分组</button>' +
            "</div>";
        }).join("");
        recList.querySelectorAll(".rec").forEach(function (el) {
          el.addEventListener("click", function (ev) {
            if (ev.target.classList.contains("edit-roles")) {
              ev.stopPropagation();
              toggleRoleEditor(parseInt(ev.target.getAttribute("data-i"), 10));
              return;
            }
            var idx = parseInt(el.getAttribute("data-i"), 10);
            selectRec(idx);
          });
        });
        state.recs.forEach(function (_, i) { state.roleEdits[i] = {}; });
      })
      .catch(function (err) {
        recList.innerHTML = '<p class="empty">推荐失败。</p>';
        handleError(err, "推荐失败");
      });
  }

  /** 展开某个图型的角色编辑区：按角色给出可选列。 */
  function toggleRoleEditor(idx) {
    var box = recList.querySelector('.role-editor[data-i="' + idx + '"]');
    if (!box) { return; }
    if (!box.hidden) { box.hidden = true; return; }
    var r = state.recs[idx];
    var cols = (state.profile && state.profile.columns) || [];
    // 常见的单列角色 + 推荐里实际出现过的角色（cols 是多列角色，也要能编）
    var common = ["x", "y", "hue", "label", "category", "value", "series", "cols"];
    var keys = common.filter(function (k) {
      return Object.prototype.hasOwnProperty.call(r.roles || {}, k) ||
             k === "x" || k === "y" || k === "hue";
    });
    var html = "";
    keys.forEach(function (k) {
      var cur = (state.roleEdits[idx] || {})[k];
      if (cur === undefined) { cur = (r.roles || {})[k]; }
      var multi = Array.isArray(cur);
      html += '<label class="role-row"><span>' + esc(k) + "</span>";
      if (multi) {
        // 多列角色（cols）：逐列勾选
        html += '<span class="role-multi">';
        cols.forEach(function (c) {
          var on = cur.indexOf(c) >= 0;
          html += '<label class="chk"><input type="checkbox" data-k="' +
            esc(k) + '" data-c="' + esc(c) + '"' + (on ? " checked" : "") +
            "> " + esc(c) + "</label>";
        });
        html += "</span>";
      } else {
        html += '<select data-k="' + esc(k) + '"><option value="">（不设）</option>';
        cols.forEach(function (c) {
          var sel = (cur === c) ? " selected" : "";
          html += '<option value="' + esc(c) + '"' + sel + ">" + esc(c) + "</option>";
        });
        html += "</select>";
      }
      html += "</label>";
    });
    html += '<button type="button" class="apply-roles" data-i="' + idx +
      '">应用并重绘</button>';
    box.innerHTML = html;
    box.hidden = false;
    box.querySelectorAll("select").forEach(function (sel) {
      sel.addEventListener("change", function () {
        state.roleEdits[idx][sel.getAttribute("data-k")] = sel.value || null;
      });
    });
    box.querySelectorAll('input[type="checkbox"]').forEach(function (chk) {
      chk.addEventListener("change", function () {
        var k = chk.getAttribute("data-k");
        var picked = Array.prototype.slice.call(
          box.querySelectorAll('input[type="checkbox"][data-k="' + k + '"]'))
          .filter(function (x) { return x.checked; })
          .map(function (x) { return x.getAttribute("data-c"); });
        state.roleEdits[idx][k] = picked.length ? picked : null;
      });
    });
    var apply = box.querySelector(".apply-roles");
    if (apply) {
      apply.addEventListener("click", function (ev) {
        ev.stopPropagation();
        selectRec(idx);
      });
    }
  }

  function selectRec(idx) {
    var r = state.recs[idx];
    if (!r) { return; }
    state.active = r;
    recList.querySelectorAll(".rec").forEach(function (el, i) {
      el.classList.toggle("active", i === idx);
    });
    previewBox.innerHTML = '<p class="empty">正在渲染 ' + esc(r.name) + " …</p>";
    var roles = {};
    Object.keys(r.roles || {}).forEach(function (k) { roles[k] = r.roles[k]; });
    // 合并用户在"调整坐标轴 / 分组"里改过的角色（null 表示不设）
    var edits = state.roleEdits[idx] || {};
    Object.keys(edits).forEach(function (k) {
      if (edits[k] === null || edits[k] === "") { delete roles[k]; }
      else { roles[k] = edits[k]; }
    });
    var body = { roles: roles };
    var t = document.getElementById("titleInput");
    if (t && t.value.trim()) { body.title = t.value.trim(); }
    api("/api/sessions/" + state.sessionId + "/render?chart=" +
        encodeURIComponent(r.name),
        { method: "POST", body: body })
      .then(function (data) {
        var imgUrl = BASE + data.png_url + "?t=" + Date.now();
        var pdfUrl = BASE + data.pdf_url;
        var html = '<img alt="' + esc(r.name) + '" src="' + esc(imgUrl) + '">';
        html += '<div class="preview-actions">' +
          '<a href="' + esc(pdfUrl) + '">下载矢量 PDF</a>' +
          '<a href="' + esc(imgUrl) + '" download>下载 PNG（600dpi）</a>' +
          "</div>";
        var fs = data.findings || [];
        if (fs.length) {
          html += '<div class="findings">';
          fs.forEach(function (f) {
            html += '<div class="finding ' + esc(f.level) + '">' +
              '<span class="chk">' + esc(f.check) + "</span>" +
              esc(f.message) + "</div>";
          });
          html += "</div>";
        } else {
          html += '<div class="finding info"><span class="chk">体检</span>' +
            "未发现压字、越界、空白等问题</div>";
        }
        previewBox.innerHTML = html;
      })
      .catch(function (err) {
        previewBox.innerHTML = '<p class="empty">渲染失败。</p>';
        handleError(err, "渲染失败");
      });
  }

  // ---------- 启动 ----------
  api("/api/settings").then(function (s) {
    serverMeta.textContent = "会话 " + s.session_ttl + "s · 单文件 ≤ " +
      s.max_upload_mb + "MB · " + (s.requires_auth ? "需 API Key" : "本地免密");
  }).catch(function () { serverMeta.textContent = ""; });
})();
