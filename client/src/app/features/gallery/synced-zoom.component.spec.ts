import { ComponentFixture, TestBed } from '@angular/core/testing';
import { SyncedZoomComponent, ZoomState, FIT_ZOOM } from './synced-zoom.component';

describe('SyncedZoomComponent', () => {
  function make(zoom: ZoomState = FIT_ZOOM): ComponentFixture<SyncedZoomComponent> {
    const fixture = TestBed.createComponent(SyncedZoomComponent);
    fixture.componentRef.setInput('src', '/thumb.jpg');
    fixture.componentRef.setInput('fullResSrc', '/full.jpg');
    fixture.componentRef.setInput('zoom', zoom);
    fixture.detectChanges();
    return fixture;
  }

  function emitted(fixture: ComponentFixture<SyncedZoomComponent>, fn: () => void): ZoomState {
    let captured: ZoomState | undefined;
    fixture.componentInstance.zoomChange.subscribe(z => (captured = z));
    fn();
    return captured!;
  }

  function api(fixture: ComponentFixture<SyncedZoomComponent>) {
    return fixture.componentInstance as unknown as {
      transform(): string;
      effectiveSrc(): string;
      onWheel(e: Partial<WheelEvent>): void;
      onDoubleClick(): void;
      onPointerDown(e: Partial<PointerEvent>): void;
      onPointerMove(e: Partial<PointerEvent>): void;
    };
  }

  // The browser-less test env reports a zero-size host and an unloaded image, so
  // the focus math is untestable until both are stubbed — and that zero size is
  // exactly what the production fallback guards against.
  const PANE = { width: 800, height: 600 };
  const NATURAL = { width: 4000, height: 3000 };

  function measure(
    fixture: ComponentFixture<SyncedZoomComponent>,
    natural: { width: number; height: number } = NATURAL,
  ): void {
    const host: HTMLElement = fixture.nativeElement;
    host.getBoundingClientRect = () => ({ ...PANE, x: 0, y: 0, top: 0, left: 0,
      right: PANE.width, bottom: PANE.height, toJSON: () => ({}) }) as DOMRect;
    const img = host.querySelector('img')!;
    Object.defineProperty(img, 'naturalWidth', { value: natural.width, configurable: true });
    Object.defineProperty(img, 'naturalHeight', { value: natural.height, configurable: true });
  }

  /** Re-feed an emitted transform as the shared zoom input, the way the parent does. */
  function apply(fixture: ComponentFixture<SyncedZoomComponent>, zoom: ZoomState): void {
    fixture.componentRef.setInput('zoom', zoom);
    fixture.detectChanges();
  }

  it('builds a translate+scale transform from the shared zoom', () => {
    const f = make({ scale: 2, tx: 10, ty: -5 });
    expect(api(f).transform()).toBe('translate(10px, -5px) scale(2)');
  });

  it('uses the thumbnail at fit scale and the full-res past it', () => {
    expect(api(make(FIT_ZOOM)).effectiveSrc()).toBe('/thumb.jpg');
    expect(api(make({ scale: 1.5, tx: 0, ty: 0 })).effectiveSrc()).toBe('/full.jpg');
  });

  function loadImage(f: ComponentFixture<SyncedZoomComponent>, size = NATURAL) {
    measure(f, size);
    f.nativeElement.querySelector('img')!.dispatchEvent(new Event('load'));
    f.detectChanges();
  }

  it('stops at original pixels, even when the original allows more than 8x', () => {
    const f = make({ scale: 9, tx: 0, ty: 0 });
    loadImage(f, { width: 8000, height: 4000 });
    const z = emitted(f, () => api(f).onWheel({ deltaY: -1, preventDefault: () => {} }));
    expect(z.scale).toBe(10);
  });

  it('uses the full image height for a portrait and ignores the thumbnail', () => {
    const f = make();
    loadImage(f, { width: 400, height: 600 });
    expect(f.componentInstance.nativeScale()).toBeNull();
    apply(f, { scale: 4.9, tx: 0, ty: 0 });
    loadImage(f, { width: 2000, height: 3000 });
    expect(emitted(f, () => api(f).onWheel({ deltaY: -1, preventDefault: () => {} })).scale).toBe(5);
    apply(f, FIT_ZOOM);
    f.componentRef.setInput('fullResSrc', '/next.jpg');
    f.detectChanges();
    expect(f.componentInstance.nativeScale()).toBeNull();
  });

  it('caps the rendered frame at 1:1 while a larger neighbour keeps zooming', () => {
    const f = make({ scale: 4, tx: 10, ty: 0 });
    f.componentRef.setInput('groupLimit', 6);
    loadImage(f, { width: 1600, height: 1200 });
    expect(api(f).transform()).toBe('translate(5px, 0px) scale(2)');
    expect(emitted(f, () => api(f).onWheel({ deltaY: -1, preventDefault: () => {} })).scale).toBeCloseTo(4.6);
  });

  it('snaps back to fit when wheeling out to scale 1', () => {
    const f = make({ scale: 1.1, tx: 40, ty: 40 });
    const z = emitted(f, () => api(f).onWheel({ deltaY: 1, preventDefault: () => {} }));
    expect(z).toEqual(FIT_ZOOM);
  });

  it('double-click requests the original and a second click cancels the pending zoom', () => {
    const fitted = make(FIT_ZOOM);
    const pending = emitted(fitted, () => api(fitted).onDoubleClick());
    apply(fitted, pending);
    expect(api(fitted).effectiveSrc()).toBe('/full.jpg');
    expect(emitted(fitted, () => api(fitted).onDoubleClick())).toEqual(FIT_ZOOM);
    const zoomed = make({ scale: 3, tx: 5, ty: 5 });
    expect(emitted(zoomed, () => api(zoomed).onDoubleClick())).toEqual(FIT_ZOOM);
  });

  it('can switch to a smaller original and back to fit', () => {
    const f = make();
    apply(f, emitted(f, () => api(f).onDoubleClick()));
    loadImage(f, { width: 400, height: 300 });
    expect(api(f).transform()).toBe('translate(0px, 0px) scale(0.5)');
    apply(f, emitted(f, () => api(f).onDoubleClick()));
    expect(api(f).transform()).toBe('translate(0px, 0px) scale(1)');
  });

  it('pans only when zoomed past fit', () => {
    const fitted = make(FIT_ZOOM);
    let fired = false;
    fitted.componentInstance.zoomChange.subscribe(() => (fired = true));
    const a = api(fitted);
    a.onPointerDown({ clientX: 0, clientY: 0, pointerId: 1, target: document.createElement('div') });
    a.onPointerMove({ clientX: 20, clientY: 20 });
    expect(fired).toBe(false);

    const zoomed = make({ scale: 2, tx: 0, ty: 0 });
    const b = api(zoomed);
    b.onPointerDown({ clientX: 0, clientY: 0, pointerId: 1, target: document.createElement('div') });
    const z = emitted(zoomed, () => b.onPointerMove({ clientX: 15, clientY: -10 }));
    expect(z).toEqual({ scale: 2, tx: 15, ty: -10 });
  });

  // The formula, on a 800x600 pane showing a 4000x3000 frame (object-contain fit
  // scale 0.2, so the image renders 800x600 and fills the pane):
  //   tx = -scale * (cx - 0.5) * naturalWidth  * fit
  //   ty = -scale * (cy - 0.5) * naturalHeight * fit
  describe('focus point (zoom onto the key subject)', () => {
    const FOCUS: [number, number] = [0.75, 0.25];

    function focused(zoom: ZoomState = FIT_ZOOM, focus: [number, number] | null = FOCUS) {
      const fixture = make(zoom);
      fixture.componentRef.setInput('focusPoint', focus);
      fixture.detectChanges();
      fixture.componentRef.setInput('fullResSrc', null);
      loadImage(fixture);
      return fixture;
    }

    it('double-click lands the focus point on the pane centre', () => {
      const f = focused();

      const z = emitted(f, () => api(f).onDoubleClick());

      expect(z).toEqual({ scale: 5, tx: -1000, ty: 750 });
      apply(f, z);
      expect(api(f).transform()).toBe('translate(-1000px, 750px) scale(5)');
    });

    it('the Z key uses the same native scale and focus as double-click', () => {
      const f = focused();

      const z = emitted(f, () => f.componentInstance.toggleZoom());

      expect(z).toEqual({ scale: 5, tx: -1000, ty: 750 });
    });

    it('stays centred without a focus point, and zooming back out still resets to fit', () => {
      const f = focused(FIT_ZOOM, null);

      expect(emitted(f, () => api(f).onDoubleClick())).toEqual({ scale: 5, tx: 0, ty: 0 });

      apply(f, { scale: 2, tx: 0, ty: 0 });
      expect(emitted(f, () => api(f).onDoubleClick())).toEqual(FIT_ZOOM);
    });

    it('stays centred while the image has not loaded', () => {
      const f = focused();
      measure(f, { width: 0, height: 0 });

      expect(emitted(f, () => api(f).onDoubleClick())).toEqual({ scale: 5, tx: 0, ty: 0 });
    });

    it('wheeling off fit re-frames, but a further step keeps the user crop', () => {
      const f = focused();

      const first = emitted(f, () => api(f).onWheel({ deltaY: -1, preventDefault: () => {} }));
      expect(first.scale).toBeCloseTo(1.15, 5);
      expect(first.tx).toBeCloseTo(-230, 5);
      expect(first.ty).toBeCloseTo(172.5, 5);

      apply(f, { scale: 2, tx: 5, ty: 5 });
      const second = emitted(f, () => api(f).onWheel({ deltaY: -1, preventDefault: () => {} }));
      expect(second.tx).toBe(5);
      expect(second.ty).toBe(5);
    });

    // The latch: a suggestion must never re-frame a crop the user chose by hand.
    it('stops re-framing once the user has panned the frame', () => {
      const f = focused({ scale: 2, tx: 0, ty: 0 });
      const a = api(f);
      a.onPointerDown({ clientX: 0, clientY: 0, pointerId: 1, target: document.createElement('div') });
      a.onPointerMove({ clientX: 40, clientY: 0 });

      apply(f, FIT_ZOOM);

      expect(emitted(f, () => a.onDoubleClick())).toEqual({ scale: 5, tx: 0, ty: 0 });
    });

    it('stops re-framing once the user has wheeled the frame past fit', () => {
      const f = focused({ scale: 2, tx: 0, ty: 0 });
      api(f).onWheel({ deltaY: -1, preventDefault: () => {} });

      apply(f, FIT_ZOOM);

      expect(emitted(f, () => api(f).onDoubleClick())).toEqual({ scale: 5, tx: 0, ty: 0 });
    });

    it('releases the latch when the pane moves to another frame', () => {
      const f = focused({ scale: 2, tx: 0, ty: 0 });
      const a = api(f);
      a.onPointerDown({ clientX: 0, clientY: 0, pointerId: 1, target: document.createElement('div') });
      a.onPointerMove({ clientX: 40, clientY: 0 });

      f.componentRef.setInput('src', '/next.jpg');
      apply(f, FIT_ZOOM);
      loadImage(f);

      expect(emitted(f, () => a.onDoubleClick())).toEqual({ scale: 5, tx: -1000, ty: 750 });
    });
  });

  // What the darkroom's per-frame chrome hangs off: where the photo actually is
  // inside a pane that letterboxes it.
  describe('letterbox insets', () => {
    /** Load the frame the way the browser does, after stubbing the two sizes. */
    function loaded(
      zoom: ZoomState = FIT_ZOOM,
      natural: { width: number; height: number } = NATURAL,
    ): ComponentFixture<SyncedZoomComponent> {
      const fixture = make(zoom);
      measure(fixture, natural);
      fixture.nativeElement.querySelector('img')!.dispatchEvent(new Event('load'));
      fixture.detectChanges();
      return fixture;
    }

    it('reports no inset until the pane and the frame have both been measured', () => {
      const f = make();
      expect(f.componentInstance.fitInsetX()).toBe(0);
      expect(f.componentInstance.fitInsetY()).toBe(0);
    });

    // 800x600 pane, 4000x3000 frame: the contain fit is 0.2 and the image fills
    // the pane exactly, so there is no letterbox to inset by.
    it('reports no inset when the frame fills the pane', () => {
      const f = loaded();
      expect(f.componentInstance.fitInsetX()).toBe(0);
      expect(f.componentInstance.fitInsetY()).toBe(0);
    });

    // 800x600 pane, 4000x1000 frame: fit 0.2, so the image renders 800x200 and
    // the bars above and below are (600 - 200) / 2 each.
    it('halves the leftover height for a frame wider than its pane', () => {
      const f = loaded(FIT_ZOOM, { width: 4000, height: 1000 });
      expect(f.componentInstance.fitInsetX()).toBe(0);
      expect(f.componentInstance.fitInsetY()).toBe(200);
    });

    // 800x600 pane, 1000x4000 frame: fit 0.15, image 150x600, bars of 325 aside.
    it('halves the leftover width for a frame taller than its pane', () => {
      const f = loaded(FIT_ZOOM, { width: 1000, height: 4000 });
      expect(f.componentInstance.fitInsetX()).toBe(325);
      expect(f.componentInstance.fitInsetY()).toBe(0);
    });

    // Past fit the image outgrows its box, so chrome traced to it belongs at the
    // pane's own corner -- which is where a zero inset puts it.
    it('shrinks the inset as the shared zoom grows, and never past zero', () => {
      const f = loaded({ scale: 2, tx: 0, ty: 0 }, { width: 4000, height: 1000 });
      expect(f.componentInstance.fitInsetY()).toBe(100);

      apply(f, { scale: 8, tx: 0, ty: 0 });
      expect(f.componentInstance.fitInsetY()).toBe(0);
    });

    it('publishes the insets as custom properties on the pane', () => {
      const host: HTMLElement = loaded(FIT_ZOOM, { width: 4000, height: 1000 }).nativeElement;
      expect(host.style.getPropertyValue('--fit-inset-y')).toBe('200px');
      expect(host.style.getPropertyValue('--fit-inset-x')).toBe('0px');
    });
  });
});
