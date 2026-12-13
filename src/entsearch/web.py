"""The minimal search page, served at `/`.

Plain HTML, CSS and JavaScript in one string: no build step, no framework, no extra
dependency. Data comes from `/answer` and `/documents/{doc_id}`, so the page inherits the
same access control as the API. The token lives in localStorage and is sent as a bearer
header; the page itself is public.
"""

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Enterprise search</title>
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 16px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         color: #1a1a1a; background: #f6f7f9; }
  header { padding: 32px 24px 16px; max-width: 860px; margin: 0 auto; }
  h1 { margin: 0 0 4px; font-size: 24px; letter-spacing: -0.02em; }
  .sub { margin: 0 0 16px; color: #555; }
  main { max-width: 860px; margin: 0 auto; padding: 0 24px 80px; }
  form { display: flex; gap: 8px; }
  input[type=text], input[type=password] { flex: 1; padding: 11px 12px; border: 1px solid #ccd0d6;
         border-radius: 8px; font: inherit; background: #fff; }
  input:focus { outline: 2px solid #2d6cdf; outline-offset: 1px; }
  button { padding: 11px 16px; border: 1px solid #2d6cdf; border-radius: 8px; background: #2d6cdf;
           color: #fff; font: inherit; cursor: pointer; }
  button:hover { background: #2559b8; }
  button.ghost { background: #fff; color: #2d6cdf; }
  .token { display: flex; gap: 8px; align-items: center; margin-bottom: 20px; font-size: 14px; }
  .token input { padding: 8px 10px; }
  .token button { padding: 8px 12px; }
  .hint { color: #666; font-size: 13px; }
  #status { margin: 16px 0 0; font-size: 14px; color: #a33; min-height: 20px; }
  #status.info { color: #555; }
  .card { background: #fff; border: 1px solid #e2e5ea; border-radius: 12px; padding: 20px 22px; margin-top: 18px; }
  .answer { white-space: pre-wrap; }
  a.cite { display: inline-block; min-width: 20px; margin: 0 2px; padding: 0 5px; border-radius: 5px;
           background: #eaf1fd; color: #1d4fa8; font-size: 13px; font-weight: 600;
           text-decoration: none; text-align: center; }
  a.cite:hover { background: #d6e4fb; }
  .meta { margin-top: 12px; color: #666; font-size: 13px; }
  h2 { font-size: 16px; margin: 28px 0 8px; }
  ol.sources { list-style: none; padding: 0; margin: 0; display: grid; gap: 12px; }
  ol.sources li { background: #fff; border: 1px solid #e2e5ea; border-radius: 10px; padding: 14px 16px; }
  li:target { border-color: #2d6cdf; box-shadow: 0 0 0 3px #eaf1fd; }
  .s-title { margin: 0 0 2px; font-weight: 600; }
  .s-meta { margin: 0 0 8px; color: #666; font-size: 12px; font-family: ui-monospace, Menlo, monospace; }
  blockquote { margin: 0 0 10px; padding-left: 12px; border-left: 3px solid #e2e5ea; color: #333;
               font-size: 14px; }
  pre.doc { white-space: pre-wrap; margin: 12px 0 0; padding: 12px; background: #f6f7f9;
            border: 1px solid #e2e5ea; border-radius: 8px; font-size: 13px; max-height: 320px; overflow: auto; }
  footer { max-width: 860px; margin: 0 auto; padding: 0 24px; color: #777; font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>Enterprise search</h1>
  <p class="sub">Ask a question about company documents. Every claim carries a citation.</p>
  <div class="token">
    <label for="token">Access token</label>
    <input id="token" type="password" autocomplete="off" placeholder="paste a token, or leave empty if anonymous is allowed">
    <button id="save" class="ghost" type="button">Save</button>
    <span id="tokenState" class="hint"></span>
  </div>
  <form id="ask">
    <input id="q" type="text" required placeholder="What are the default size limits for multipart uploads?">
    <button type="submit">Ask</button>
  </form>
</header>
<main>
  <p id="status" role="status"></p>
  <article id="result" class="card" hidden>
    <div id="answer" class="answer"></div>
    <p id="meta" class="meta"></p>
  </article>
  <h2 id="sourcesTitle" hidden>Sources</h2>
  <ol id="sources" class="sources"></ol>
</main>
<footer>Answers come only from indexed documents. The citation number points at the source below.</footer>
<script>
(function () {
  var tokenInput = document.getElementById('token');
  var tokenState = document.getElementById('tokenState');
  var form = document.getElementById('ask');
  var queryInput = document.getElementById('q');
  var status = document.getElementById('status');
  var result = document.getElementById('result');
  var answerBox = document.getElementById('answer');
  var meta = document.getElementById('meta');
  var sourcesTitle = document.getElementById('sourcesTitle');
  var sources = document.getElementById('sources');

  function token() { return localStorage.getItem('es_token') || ''; }

  function showTokenState() {
    tokenState.textContent = token() ? 'token saved' : 'no token';
  }

  document.getElementById('save').addEventListener('click', function () {
    var value = tokenInput.value.trim();
    if (value) { localStorage.setItem('es_token', value); } else { localStorage.removeItem('es_token'); }
    tokenInput.value = '';
    showTokenState();
  });

  function headers() {
    var out = { 'Content-Type': 'application/json' };
    if (token()) { out['Authorization'] = 'Bearer ' + token(); }
    return out;
  }

  function setStatus(text, info) {
    status.textContent = text || '';
    status.className = info ? 'info' : '';
  }

  function clearResults() {
    answerBox.textContent = '';
    meta.textContent = '';
    sources.textContent = '';
    result.hidden = true;
    sourcesTitle.hidden = true;
  }

  // Build the answer without innerHTML: markers become anchors, the rest stays text.
  function renderAnswer(text) {
    var parts = text.split(/(\\[\\d{1,2}\\])/g);
    parts.forEach(function (part) {
      var match = part.match(/^\\[(\\d{1,2})\\]$/);
      if (match) {
        var link = document.createElement('a');
        link.className = 'cite';
        link.href = '#src-' + match[1];
        link.textContent = match[1];
        answerBox.appendChild(link);
      } else if (part) {
        answerBox.appendChild(document.createTextNode(part));
      }
    });
  }

  function sourceCard(citation) {
    var li = document.createElement('li');
    li.id = 'src-' + citation.marker;

    var title = document.createElement('p');
    title.className = 's-title';
    title.textContent = citation.marker + '. ' + citation.title;
    li.appendChild(title);

    var info = document.createElement('p');
    info.className = 's-meta';
    info.textContent = citation.source_type + '  ·  ' + citation.doc_id;
    li.appendChild(info);

    var quote = document.createElement('blockquote');
    quote.textContent = citation.snippet;
    li.appendChild(quote);

    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'ghost';
    button.textContent = 'Open document';
    var body = document.createElement('pre');
    body.className = 'doc';
    body.hidden = true;
    button.addEventListener('click', function () {
      if (!body.hidden) { body.hidden = true; button.textContent = 'Open document'; return; }
      button.textContent = 'Loading…';
      fetch('/documents/' + encodeURIComponent(citation.doc_id), { headers: headers() })
        .then(function (response) {
          if (!response.ok) { throw new Error('HTTP ' + response.status); }
          return response.json();
        })
        .then(function (doc) {
          body.textContent = doc.text;
          body.hidden = false;
          button.textContent = 'Hide document';
        })
        .catch(function (error) {
          body.textContent = 'Could not load this document (' + error.message + ').';
          body.hidden = false;
          button.textContent = 'Hide document';
        });
    });
    li.appendChild(button);
    li.appendChild(body);
    return li;
  }

  form.addEventListener('submit', function (event) {
    event.preventDefault();
    var question = queryInput.value.trim();
    if (!question) { return; }
    clearResults();
    setStatus('Searching…', true);

    fetch('/answer', {
      method: 'POST',
      headers: headers(),
      body: JSON.stringify({ query: question, top_k: 8 })
    })
      .then(function (response) {
        if (response.status === 401) { throw new Error('This token is not accepted. Paste a valid token.'); }
        if (!response.ok) { throw new Error('The service returned HTTP ' + response.status + '.'); }
        return response.json();
      })
      .then(function (data) {
        setStatus('');
        result.hidden = false;
        renderAnswer(data.answer);
        var parts = [data.model, data.mode, Math.round(data.total_latency_ms) + ' ms'];
        if (data.refused) { parts.unshift('no answer in the indexed documents'); }
        if (data.unverified) { parts.push('unverified: no citation'); }
        meta.textContent = parts.join('  ·  ');
        if (data.citations.length) {
          sourcesTitle.hidden = false;
          data.citations.forEach(function (citation) { sources.appendChild(sourceCard(citation)); });
        }
      })
      .catch(function (error) {
        setStatus(error.message);
      });
  });

  showTokenState();
})();
</script>
</body>
</html>
"""
