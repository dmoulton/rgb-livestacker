# WebStacker

A standalone, cross-platform live-stacking tool for a **mono camera cycling
through RGB filters**. It watches a capture folder, routes each sub to a
per-filter running stack, aligns every frame to a common reference, combines
the channels into a live colour preview, and serves that preview to a browser
with **linked** black-point / midtones / gamma / contrast controls — adjustments
on the *combined* image, not per channel.

See [`docs` design notes](../../Pictures/astro/nina/docs/rgb-livestacker-design-notes.md)
for the reasoning behind the design.

## Setup

Needs Python 3.11+ ([python.org](https://www.python.org/downloads/); on Windows
tick "Add python.exe to PATH").

**macOS / Linux** — in a terminal, from this folder:

```bash
./install.sh
```

**Windows** — double-click `install.bat` (or run it from a command prompt).

That creates a `.venv` here and installs everything. Run it once; re-run only
after pulling new code.

## Usage

### Web control page

Everything is set up, started and stopped in a browser, on the computer that
does the stacking or from a phone or tablet. On that computer, double-click **`Control.command`** (macOS) or **`control.bat`**
(Windows), or run `python -m livestacker --control`, and leave it running.

1. The page opens on that computer. Set a **control password** there.
2. From a phone on the same network, open `http://<computer's address>:8090/`
   (the console prints it) and sign in.
3. Tick **Share on local network** under *Sharing and passwords* so phones can
   open the viewing page as well.

On Windows, allow Python through the firewall on **private** networks when asked.

- **Folders** are listed by the computer. From another device you can pick only
  inside your home folder, folders already chosen, and any added with
  `--browse-root DIR` (remembered). At the computer you can pick anything.
- **Local network only.** It has its own port and password, and refuses public
  addresses and names, so don't put a tunnel in front of it. It is plain http:
  use a network you trust.
- **Forgot the password?** Delete `control.json` and set it again at the computer.
- The viewing page's viewer and host passwords are held in memory, so set them
  again after the control service restarts.
- Stopping the control service stops the stacker with it. It does not yet start
  by itself at sign-in.

### Command line

```bash
./livestack.sh --replay "/path/to/old/session"     # test on old data, no rig
./livestack.sh --watch  "/path/to/capture/folder"  # live
```
```bat
livestack.bat --replay "C:\path\to\old\session"
livestack.bat --watch  "C:\path\to\NINA\Images"
```

The control page has a list of folders, with *Add a folder…* and *Remove*, for the
same thing: add as many capture folders as you like (say one per night, or one per drive).
Before starting it warns if a folder is missing, or if the folders look like different
targets (everything is aligned to the very first frame, so another target's subs
would be rejected). The list is chosen at start; changing it means restarting.

Then open <http://localhost:8080/>. The page's live connection runs over that same
port (`/ws`), so it also works through a tunnel or reverse proxy that forwards only
the web port (e.g. `ssh -R 80:localhost:8080 localhost.run`). Note there is no
password: anyone with a public tunnel URL can see the live image. Any option below can be added to the
command. (`--watch` recurses, so point it at NINA's image root.)

**Zoom** is in real image pixels: **100%** shows one image pixel per screen
pixel (a big stack overflows the window — scroll, or click-and-drag to pan),
**Fit** shrinks the whole image to the window and follows it as it resizes, and
every other percentage scales from that same 100%. Mouse wheel zooms at the
cursor, `+` / `-` zoom, `1` is 100%, `0` is Fit, and double-click toggles
between them. The browser is sent the full-resolution image automatically once
you zoom past what the downscaled preview can show.

**Phones and other computers.** Tick *Share on local network* and the control
page shows the address to type, under Start and Stop. Use that number rather than a
`.local` name, which many Android phones can't look up.

**Host view (optional).** Type a *Host password* on the control page (or set
`LIVESTACK_HOST_PASSWORD`). Use **Host sign in** at the bottom of the web page,
from any device, and you are the host. The button is hidden from everyone else
until you sign out (or 24 hours pass, or the stacker restarts), so sign out
before moving to another device. Every other browser then has a **Get
host's view** button that copies your display settings as they are at that
moment; nothing changes on their screen unless they press it, except that a
first-time visitor starts on your view. It reads **Showing host's view** while
the two match. Zoom and position are never copied. If you are signed in on two
devices (possible from the login page), the one you changed last wins. The host password must differ from the
viewer password; on the login page it lets you in and makes you host in one go.
Restarting the stacker signs you out. Wrong guesses at *Host sign in* lock it for
a while, for whoever made them; viewers aren't affected.

**Poor frames.** A sub is left out, and counted under *Rejected*, when compared
with the recent ones of the same filter and exposure it has less than 40% of the
stars (cloud), stars 1.5 times their size (blur), or clearly stretched stars
(trailing). The log says which. A change that lasts becomes the new normal: after
8 such blurred or trailed subs in a row, or 30 cloudy ones. Turn it off under
*Processing* on the control page (`--keep-poor-frames`).

**About this object.** When the object name is one the app knows (all of Messier,
and popular NGC, IC and Sharpless targets), the viewing page shows its type,
constellation and how many light-years away it is. A viewer can close the card
with **×** and bring it back with **ⓘ** at the top; their browser remembers. It works offline. The
list is in `livestacker/catalog.py`; distances are approximate.

**Message to viewers.** While signed in as host, type a line under *Message to
viewers* and press **Send**: it appears across the top of everyone's picture,
including people who join later. Each viewer can close it, and sending again
brings it back. **Clear** takes it down for everyone. Pages keep showing it while
the stacker is stopped, and the control service puts it back at the next Start
(it is forgotten when the control service itself stops).

**Password (optional).** Type a *Viewer password* on the control page (not saved;
set it again after the control service restarts). With a password set, a browser sees a
login page first (with a Show/Hide button for what it types), and the page, the
PNG download and the live connection all need it. A login lasts 24 hours in that
browser, or until you press **Sign out** (which also cuts that login's live
connection) or restart the stacker. Any password is accepted, with no length or
content rules, but guessing is throttled: five wrong tries lock that visitor
out for 30 seconds, then 1 minute, 2, 4 ... up to an hour (restarting the stacker
clears a lockout). Other visitors are not affected, unless 100 wrong tries arrive
within 10 minutes, which pauses all sign-ins for a minute. With a host password
set, getting the viewer password right does not reset the count. From the command line, set the
`LIVESTACK_PASSWORD` environment variable instead (a flag would show in process
listings). With no password, nothing is asked.

Over plain `http://` the password travels as text, so on a LAN anyone watching
the network can read it; over an `https://` tunnel (localhost.run) it is
encrypted, and the login cookie is marked Secure there. Use the https address
only. The raw websocket port is bound to this machine only; browsers reach it
through the web port. The tunnel service terminates the encryption on its own
servers, so it can in principle see what passes through.

**One view each.** On your own network, each device has one live view: opening
it again (another tab or browser) moves it there, and the old one says so and
waits, with a **Use it here** button. Through a Cloudflare tunnel, where many
people can share an address, it is one per browser and at most four per address.
This relies on phones reaching the computer directly; behind a second router that
hides their addresses, they would all count as one device.

**Are you watching?** A page that is off screen (another tab, a locked phone) is
sent no pictures, and gets the latest one as soon as it returns. After 5 minutes
like that it asks *Are you watching?*, and disconnects 5 minutes later unless
**Yes** is pressed (both times are set under *Sharing and passwords* on the
control page, and apply at once). A hidden page can't alert anyone, so most people who are away
that long will just find it disconnected, with a **Reconnect** button. This
applies to the host too. The control page shows how many of the
connected browsers are watching; a page counts while it is on screen, whether or
not someone is looking at it.

**Public star party.** No viewer password, a host password, *Share on local
network* ticked, and *Most browsers at once* raised to the crowd you expect. Give the
Wi-Fi a password of its own: the pages are plain http, so on an open network
others can read the host and control passwords as you type them.

**Public internet (Cloudflare).** `cloudflared tunnel --url http://localhost:8080`
prints an https address. Set both passwords, and forward the web port only, never
the control page's. Per-visitor lockouts and limits use the address Cloudflare
reports; other tunnels don't say who is who, so their visitors share one lockout.

Other protections, on whether or not a password is set: connections that go quiet
for 10 seconds are dropped; at most 16 live browsers (*Most browsers at once*, 1 to 500; it can
be changed while the stacker is running and takes effect for the next browser,
and the control page shows "3 of 16 browsers connected"), and a matching number of web
connections; one viewer's slider moves are redrawn a few times a second at most,
less for full-size pictures; each visitor can fetch one full-size PNG at a time,
2 are rendered and 8 sent at once (extra ones are turned away and can retry);
other websites can't open the live connection; wrong passwords are logged; only the stacker's own page is served (no file browsing); responses carry
a strict content-security policy and the usual anti-framing / no-sniff headers;
and the browser is sent file names, never your folder paths.

Several browsers can connect at once. The stack is shared, but the display
settings (stretch, gamma, green-noise, luminance, zoom, panel) are **per
browser**: each is remembered in that browser, and the server renders each one
its own preview, so moving a slider in one never changes another's picture. The
"Save full-res PNG" link downloads the image with *that* browser's settings.
The file is named after the object, for example `M45-livestack.png`, and records
inside it the object, the subs in the picture and their total exposure, the
camera and telescope, and when the first sub was taken. The observing site is
never written.
On an iPhone or iPad it opens the full-size image on the page instead: touch and
hold it and choose **Save to Photos**.

On a phone held upright the image sits at the top with the controls underneath,
so you can watch it change as you drag a slider; the arrow beside the zoom
buttons hides the controls for a full-screen image. Pinch to zoom the image and
drag with one finger to move around it. Phones also get bigger tap
targets, a folded **Session** table, and only the stretch sliders that are
currently in use.

The control page shows how many browsers are connected right now.

### Options

| flag | meaning |
|---|---|
| `--watch DIR` / `--replay DIR` | live folder watch, or replay an existing one. **Repeat it to use several folders** (`--watch /a --watch /b`): subs already on disk are stacked in the order they were captured (by `DATE-OBS` / EXIF time, not by name), and new ones are picked up in any of the folders. A folder given twice, or inside another listed folder, counts once; one that can't be found is skipped with a warning |
| `--interval N` | replay pacing, seconds per frame (default 2) |
| `--limit N` | replay only the first N frames |
| `--no-catch-up` | watch: ignore FITS already in the folder (default: stack them too, so a late start / restart doesn't lose subs) |
| `--host 0.0.0.0` | expose to the LAN (default: localhost only) |
| `--web-port` / `--ws-port` | ports (default 8080 / 8081) |
| `--bias PATH` | master bias: a FITS file, a folder of bias subs, or a folder of masters for several settings (also used on the dark and flats) |
| `--dark PATH` | master dark: a FITS file, a folder of dark subs to median-combine, or a **library** folder of masters for several settings |
| `--flat PATH` | master flat(s): a FITS file, or a folder of raw flats (grouped by `FILTER`, one master per filter) |
| `--no-hot-pixel` | disable per-frame hot/cold pixel correction (on by default) |
| `--hot-pixel-sigma N` | hot-pixel detection threshold, robust sigma (default 8) |
| `--no-sigma-clip` | disable rolling per-pixel trail/cosmic rejection (on by default) |
| `--sigma-clip-kappa N` | sigma-clip rejection threshold (default 3.0) |
| `--max-viewers N` | most browsers connected at once (default 16, 1-500). *Most browsers at once* on the control page changes it live; more viewers means more upload bandwidth and a bigger share of the CPU |
| `--away-minutes N` / `--away-answer-minutes N` | "Are you watching?": how long a page is hidden before it is asked, and how long it has to answer (default 5 and 5) |
| `--object-name NAME` | the target's name, shown at the top of the web page and in the tab title (default: the `OBJECT` header of the first light frame; the control page fills its box from the folder, and anything you type there wins) |
| `--osc-debayer auto\|bilinear\|superpixel` | colour cameras: full resolution, half resolution (faster, ~1/4 the memory), or auto (full up to 12 MP) |
| `--no-narrowband` | ignore narrowband (H / O / S) subs — skipped on arrival, so the stack is RGB (+L) only |
| `--no-background` | disable gradient/background subtraction |
| `--no-auto-wb` | disable automatic per-channel white balance |
| `--background-box N` | background mesh box size in px (default 128) |
| `--crop-top/-bottom/-left/-right N` | trim N rows/columns off every raw frame (a permanently bad sensor edge) |
| `--preview-px N` | longest preview edge sent to the browser (default 1600); a browser zoomed in past that is sent the full-size image |
| `-v` | verbose logging |

### Colour cameras (OSC)

A one-shot-colour camera works as well as a mono one with filters: point the
stacker at a folder of **Canon raw (`.cr2`, `.cr3`)** or **Bayer FITS** subs (any
FITS with a `BAYERPAT` keyword: ZWO, QHY, Seestar S50, NINA-saved colour frames ...)
and it stacks them as red, green and blue channels, with the same alignment,
background removal, colour balance and stretch as everything else. Canon files
need the `rawpy` package (it is in `requirements.txt`; re-run `install.sh` /
`install.bat` after updating). They are read as linear data with no camera white
balance, gamma or brightness applied; exposure, ISO and time come from the EXIF.

- Dark, flat and bias frames (`--dark`, `--flat`, `--bias`) can be raw or FITS and
  are applied to the raw mosaic *before* debayering. A colour flat is normalised
  per colour, so it fixes vignetting and dust shadows without changing the colour
  balance. Hot pixels are cleaned per colour too.
- **Resolution.** `--osc-debayer bilinear` keeps full resolution; `superpixel`
  turns each 2x2 tile into one true-colour pixel (half the width and height, no
  interpolation, about a quarter of the memory and much faster); the default
  `auto` is full up to 12 MP and half above that. Measured on 24 MP Canon frames
  (6024 x 4022): half resolution takes ~3 s a sub and ~1.6 GB; full resolution
  ~5 s and ~5.6 GB. *Colour camera resolution* on the control page sets it.
  The crop-edge options count pixels *after* this step.
- Raw files carry no `IMAGETYP`, so calibration frames are recognised by name: a
  file in a folder named `DARK` / `FLAT` / `BIAS` / `OFFSET` / `SNAPSHOT`, or a file
  name starting with `dark_` / `flat_` / `bias_`, is not stacked as a light.

## How it works

1. **Watch / replay** the folder; wait for each FITS file to finish writing.
2. **Calibrate**, per light frame:
   - master-bias subtraction (`--bias`); when given, the dark master and the
     flats are bias-subtracted too, so an exposure-scaled dark is exact;
   - master-dark subtraction (`--dark`), validated against the light's
     exposure / gain / offset / binning / temperature, with warnings on a
     mismatch. A dark that still contains the camera's baseline is only scaled to
     another exposure when a bias separates the two;
   - **libraries:** point `--dark` (or `--bias`) at a folder holding masters for
     several settings and the one matching each sub is picked: same size, gain,
     offset and binning, then the nearest exposure and temperature. Files are only
     median-combined with others of the *same* settings. If nothing matches,
     nothing is applied, and it says so;
   - masters saved on a **0 to 1 scale** (Siril, PixInsight) are converted to
     camera counts. A dark whose baseline has **already been removed** (it sits
     near zero) is recognised, so the bias isn't taken off it twice; it needs the
     matching bias to remove the baseline from the lights;
   - **saved masters:** a flat, dark or bias combined from several frames is saved
     in a `webstacker-master` folder beside them and reused at the next start. It
     is rebuilt if a frame is added, removed or changed; deleting the folder is
     always safe. While one is being built the control page and the viewing page say so
     (the server is already up, and subs wait in line);
   - anything wrong with calibration (skipped, mismatched) is shown in an amber
     box at the top of the web page and highlighted in the control page's log;
   - flat-field division (`--flat`), one master flat per `FILTER`, applied to
     the matching channel (warns + skips on a shape mismatch);
   - a per-frame hot/cold pixel cosmetic correction — needs no calibration
     frames, and is what stops hot pixels from smearing into diagonal "walking
     noise" as the mount dithers.
3. **Route** by the `FILTER` header keyword into a per-channel accumulator.
4. **Register** every frame — any filter — to the first frame received, with
   `astroalign` (triangle star matching, no plate solve). This is what keeps
   the independently-growing channel stacks from drifting apart.
5. **Stack**: each sub's sky is first brought to the stack's level (it drifts over
   a night; left in, the drift blunts rejection and leaves steps at dithered
   edges). Then a per-pixel running mean (Welford) with a rolling sigma-clip — an
   incoming value more than `kappa` sigma from the running mean is dropped for
   that pixel, rejecting satellite / aircraft trails and cosmics that land in a
   single frame. That test can't judge a filter's first few subs, so each pixel
   also remembers its highest sample and takes it back out ("look-back") wherever
   it stands more than `kappa + 1` sigma from all the others: a trail in any sub,
   the first included, fades once the filter has 4 subs and is gone by about 6.
   (One outlier per pixel: where two trails cross in different subs, one stays.)
   Only normally-quiet (sky) pixels are eligible for either test, so they never
   eat a star PSF that legitimately swings frame to frame. Per-pixel
   coverage is tracked so partially-overlapping (dithered / flipped) frames
   still contribute; the combined result is cropped to the region every channel
   covers *by a healthy fraction of its frames*, so the ragged dither border —
   and a strip the field drifted off early — never appear.
6. **Background**: a `photutils` `Background2D` surface per channel —
   sigma-clipped per mesh cell, with bright sources and the frame border
   masked out, so the nebula does not bias its own background. Gated on a
   minimum sub count, cached and refreshed every few frames.
7. **White balance**: detect the field stars, measure each one's flux in R, G
   and B, and scale the channels so the *median* star is neutral — star colour
   tracks the system throughput per filter (bandpass, QE, atmospheric
   extinction), not the nebula's emission lines. Falls back to bright-percentile
   matching when too few stars are found.
8. **Combine** to linear RGB. If a luminance (`L`) channel is present, its
   stack replaces the brightness of the RGB while the colour is kept (LRGB),
   blended by a live slider. The colour comes from a slightly blurred copy of
   the RGB stack (colour noise is far less visible than brightness noise) and
   fades to neutral grey where the RGB has no signal, so dark sky isn't
   speckled; Auto stretch uses statistics of the L-carrying image when it's shown.
   While a backlog of subs is queued (a catch-up, a fast replay) the combined
   image is rebuilt when the queue drains or every 10 s, not after every sub, and
   slider moves are rendered on their own thread so they stay responsive.
   With an Ha channel (`FILTER` = `H`) and RGB, an **Ha enhance** slider appears:
   the Ha stack minus the stars (scaled from the measured Ha/R star-flux ratio)
   is added into red, so the nebula's emission is boosted without brightening
   stars. It only ever adds red: where a dark cloud makes that difference negative,
   it is lifted back to zero (so the Horsehead doesn't turn teal). Strength 1
   puts the brightest Ha at about half-scale in red, whatever
   the Ha exposure time. It is per browser, like the other display settings, and an **Include
   narrowband** checkbox next to it switches back to RGB only.
   With only luminance frames (no colour yet) the L stack is shown as a
   monochrome image, and becomes LRGB as colour subs arrive.
   Dark / flat / bias frames found in a watched tree (by `IMAGETYP`) are skipped.
9. **Brightness scale.** White sits at the very top of the data (only the
   brightest 0.001% of pixels clip), so globular-cluster cores and galaxy nuclei
   keep their detail instead of turning into flat white discs, and the sky rests
   a little above black, so its noise isn't cut in half.
10. **Linked stretch**: one black/midtones/gamma/contrast curve through all
   three channels, plus an optional green-noise (SCNR) slider, applied live in
   the browser without re-stacking. **Auto** works like the screen stretch in
   PixInsight / NINA: black just below the sky, midtones set so the sky shows at
   the **Auto stretch strength** (default 0.20). Lower it to keep bright cores
   gentler; raise it to lift faint nebulosity. Each browser has its own.

## Tests

```bash
.venv/bin/python -m pytest -q          # needs requirements-dev.txt
```

The meridian-flip test uses whatever session with a pier-side change it finds
under `~/Pictures/astro/nina` (override with `NINA_DIR`); it skips if there
isn't one.

## Status / roadmap

Working, including across a meridian flip (`astroalign` is rotation-invariant
and a 180°-rotated sensor covers the same footprint) and LRGB. Not yet done:
affine / distortion registration (residual star smear on very low-altitude
targets), background-model smoothing early in a session, PyInstaller packaging.
