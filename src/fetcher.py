"""Polite web fetching: robots.txt, a delay between requests, retries, a disk cache,
and optional JavaScript rendering with Playwright for sites that build pages in the browser."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from urllib import robotparser
from urllib.parse import urlparse

import requests
from bs4.dammit import UnicodeDammit
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .utils import JsonCache, sha256

log = logging.getLogger(__name__)

ROBOTS_AGENT = "ResearchOutreachPipeline"   # the name robots.txt rules are checked against


@dataclass
class Page:
    url: str            # the address we asked for
    final_url: str      # the address after redirects (use this as the base for relative links)
    html: str
    from_cache: bool = False


class BrowserRenderer:
    """Loads pages in headless Chromium so JavaScript-built content is visible.

    Needs:  pip install playwright   and then   playwright install chromium
    """

    def __init__(self, user_agent: str, timeout_s: float, executable_path: str = ""):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "render_javascript is on, but Playwright is not installed. Run:\n"
                "    pip install playwright\n    playwright install chromium") from exc
        self._pw = sync_playwright().start()
        launch_args: dict = {"headless": True}
        if executable_path:
            launch_args["executable_path"] = executable_path
        self._browser = self._pw.chromium.launch(**launch_args)
        self._context = self._browser.new_context(user_agent=user_agent)
        self.timeout_ms = int(timeout_s * 1000)

    def render(self, url: str) -> tuple[str, str, int]:
        page = self._context.new_page()
        try:
            response = page.goto(url, timeout=self.timeout_ms, wait_until="domcontentloaded")
            try:
                page.wait_for_load_state("networkidle", timeout=8000)
            except Exception:
                pass  # busy sites never go fully idle; what has loaded is enough
            return page.content(), page.url, (response.status if response else 200)
        finally:
            page.close()

    def close(self) -> None:
        for closer in (self._context.close, self._browser.close, self._pw.stop):
            try:
                closer()
            except Exception:
                pass


class Fetcher:
    def __init__(self, crawler_cfg: dict, cache: JsonCache):
        self.cache = cache
        self.delay = float(crawler_cfg.get("request_delay_seconds", 1.0))
        self.timeout = float(crawler_cfg.get("timeout_seconds", 20))
        self.verify = bool(crawler_cfg.get("verify_ssl", True))
        self.respect_robots = bool(crawler_cfg.get("respect_robots_txt", True))
        self.cache_seconds = float(crawler_cfg.get("page_cache_days", 7)) * 86400
        self.user_agent = crawler_cfg.get("user_agent") or ROBOTS_AGENT
        self.max_bytes = 6 * 1024 * 1024

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.9",
        })
        retry = Retry(total=2, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=frozenset(["GET"]), respect_retry_after_header=True)
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self._robots: dict[str, robotparser.RobotFileParser] = {}
        self._last_hit: dict[str, float] = {}
        self._warned: set[str] = set()
        self.renderer: BrowserRenderer | None = None
        if crawler_cfg.get("render_javascript"):
            self.renderer = BrowserRenderer(self.user_agent, self.timeout,
                                            crawler_cfg.get("browser_executable_path") or "")
        self.stats = {"fetched": 0, "from_cache": 0, "failed": 0, "robots_blocked": 0, "not_html": 0}

    # ------------------------------------------------------------------ robots.txt
    def _robots_for(self, url: str) -> robotparser.RobotFileParser:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base in self._robots:
            return self._robots[base]
        rp = robotparser.RobotFileParser()
        try:
            resp = self.session.get(base + "/robots.txt", timeout=self.timeout, verify=self.verify)
            if resp.status_code in (401, 403):
                rp.disallow_all = True
            elif resp.status_code >= 400:
                rp.allow_all = True
            else:
                rp.parse(resp.text.splitlines())
        except requests.RequestException:
            rp.allow_all = True   # robots.txt unreachable: treat as no rules
        self._robots[base] = rp
        return rp

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        return self._robots_for(url).can_fetch(ROBOTS_AGENT, url)

    def _polite_wait(self, url: str) -> None:
        host = urlparse(url).netloc
        delay = self.delay
        if self.respect_robots:
            crawl_delay = self._robots_for(url).crawl_delay(ROBOTS_AGENT)
            if crawl_delay:
                delay = max(delay, min(float(crawl_delay), 10.0))
        last = self._last_hit.get(host)
        if last is not None:
            wait = delay - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    def _warn_once(self, key: str, message: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning(message)

    # ------------------------------------------------------------------ fetching
    def fetch(self, url: str) -> Page | None:
        """Return the page, or None if it is blocked, broken or not HTML."""
        key = sha256("page", url)
        cached = self.cache.get(key)
        if cached and time.time() - cached.get("fetched_at", 0) < self.cache_seconds:
            self.stats["from_cache"] += 1
            return Page(url=url, final_url=cached["final_url"], html=cached["html"], from_cache=True)

        if not self.allowed(url):
            self.stats["robots_blocked"] += 1
            log.debug("robots.txt disallows %s", url)
            return None

        self._polite_wait(url)
        if self.renderer is not None:
            try:
                html, final_url, status = self.renderer.render(url)
            except Exception as exc:
                log.debug("Browser failed on %s: %s", url, exc)
                self.stats["failed"] += 1
                return None
            if status >= 400:
                self.stats["failed"] += 1
                return None
        else:
            result = self._get(url)
            if result is None:
                return None
            html, final_url = result

        self.stats["fetched"] += 1
        self._hint_if_javascript_page(html, url)
        self.cache.set(key, {"final_url": final_url, "html": html, "fetched_at": time.time()})
        return Page(url=url, final_url=final_url, html=html)

    def _get(self, url: str) -> tuple[str, str] | None:
        host = urlparse(url).netloc
        try:
            resp = self.session.get(url, timeout=self.timeout, verify=self.verify,
                                    stream=True, allow_redirects=True)
        except requests.exceptions.SSLError as exc:
            if "certificate" in str(exc).lower():
                self._warn_once("ssl:" + host,
                                f"   ! SSL certificate problem on {host}. If you trust this site, set "
                                "crawler.verify_ssl: false in config.yaml and run again.")
            else:
                log.debug("SSL error for %s: %s", url, exc)
            self.stats["failed"] += 1
            return None
        except requests.RequestException as exc:
            log.debug("Request failed for %s: %s", url, exc)
            self.stats["failed"] += 1
            return None

        with resp:
            if resp.status_code != 200:
                if resp.status_code in (401, 403):
                    self._warn_once("403:" + host,
                                    f"   ! {host} refused access (HTTP {resp.status_code}). Some sites block "
                                    "automated tools; see Troubleshooting in README.md.")
                log.debug("HTTP %s for %s", resp.status_code, url)
                self.stats["failed"] += 1
                return None
            content_type = resp.headers.get("Content-Type", "").lower()
            if content_type and "html" not in content_type and "xml" not in content_type:
                self.stats["not_html"] += 1
                return None
            body = b""
            for chunk in resp.iter_content(chunk_size=65536):
                body += chunk
                if len(body) > self.max_bytes:
                    break
            final_url = resp.url

        charset = re.search(r"charset=([\w\-]+)", content_type)
        dammit = UnicodeDammit(body, [charset.group(1)] if charset else [], is_html=True)
        html = dammit.unicode_markup or body.decode("utf-8", errors="replace")
        return html, final_url

    def _hint_if_javascript_page(self, html: str, url: str) -> None:
        if self.renderer is not None:
            return
        scripts = len(re.findall(r"<script\b", html, re.I))
        text = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", html, flags=re.S | re.I)
        if scripts >= 5 and len(text.split()) < 80:
            self._warn_once("js:" + urlparse(url).netloc,
                            f"   ! {url} looks almost empty without JavaScript. If no professors are found, "
                            "set crawler.render_javascript: true in config.yaml (needs Playwright).")

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
        self.session.close()
