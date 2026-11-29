# Building nrsc5.exe on your own PC (Windows)

sdrspec's HD Radio feature uses the open-source decoder **nrsc5**
(<https://github.com/theori-io/nrsc5>, GPLv3). There is no official Windows download, so you build
it once with MSYS2. It takes about 20 minutes, needs about 2 GB of disk space (most of it MSYS2,
which you can delete afterwards) and an internet connection. A copy you build yourself is also
free of the "downloaded from the internet" mark that makes Windows block files.

## 1. Install MSYS2

1. Download the installer from <https://www.msys2.org> and run it. Accept the default folder
   `C:\msys64`.
2. At the end, untick "Run MSYS2 now" and finish.

## 2. Open the right terminal

From the Start menu open **"MSYS2 MinGW x64"** (the blue icon).

> Not "MSYS2 MSYS", "UCRT64" or "CLANG64". Only the MinGW x64 terminal sets up the compiler
> variables the build needs, and a build from another terminal fails or makes an exe that needs
> extra DLLs.

## 3. Update MSYS2

```
pacman -Syu
```

Answer `Y` when asked. If it tells you to close the window, close it, open **MSYS2 MinGW x64**
again and run:

```
pacman -Su
```

## 4. Get the source and build

Copy these lines one at a time into the same window (answer `Y` to questions):

```
pacman -S --needed git
git clone https://github.com/theori-io/nrsc5.git
cd nrsc5
git checkout 631abc1
support/msys2-build -j4
```

* `git checkout 631abc1` gives exactly the version the author of this repo tested. Leave that line
  out to build the newest version instead.
* The build downloads and compiles its own libraries, so it takes several minutes. When it
  succeeds, the last lines are `Installing: ...nrsc5.exe` with no error before them.

The finished program is `C:\msys64\mingw64\bin\nrsc5.exe`. Built this way (static) it needs no other
files. sdrspec looks in that folder by itself, so nothing needs to be copied.

## 5. Test it

In the same terminal:

```
nrsc5
```

It should print a usage message starting with `Usage:`. An optional full test with the sample
recording that comes with nrsc5:

```
cd ~/nrsc5/support
xz -d sample.xz
nrsc5 -r sample 0
```

You should see lines such as `Synchronized` and `Station name:`.

## 6. Use it in sdrspec

Start sdrspec, choose an FM preset that has HD Radio in its name (or switch to WFM mode, tune a
station and tick **Auto-decode HD Radio**). If sdrspec says it cannot find nrsc5, paste the full
path `C:\msys64\mingw64\bin\nrsc5.exe` into the *HD Radio* box, or copy `nrsc5.exe` into the
sdrspec folder next to `run.bat`.

## 7. Optional: free the disk space

Copy `nrsc5.exe` out of `C:\msys64\mingw64\bin` into the sdrspec folder. Then you can uninstall
MSYS2 (Settings → Apps → MSYS2) and delete `C:\msys64`.

## If Windows still blocks it

* **"Windows protected your PC" / blocked by SmartScreen:** click *More info* → *Run anyway*.
* **Antivirus quarantined it:** restore it from the protection history and add an exclusion for
  the file. Self-built, unsigned programs sometimes trigger a false alarm.
* **Smart App Control** (Windows Security → App & browser control) blocks programs that are
  neither signed nor well known, including ones you built yourself, and offers no "allow" button.
  The only way around it is turning Smart App Control off, which cannot be undone without
  reinstalling Windows. Only do that if you accept that trade-off.
* **sdrspec runs but there is no HD Radio:** HD Radio needs the 768000 sample rate and a station
  with a digital signal. A weak station may lock slowly or not at all.
