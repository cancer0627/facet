import { ChangeDetectionStrategy, Component, computed, input, model, TemplateRef, viewChildren } from '@angular/core';
import { NgTemplateOutlet } from '@angular/common';
import { MatIconModule } from '@angular/material/icon';
import { MatButtonModule } from '@angular/material/button';
import { MatTooltipModule } from '@angular/material/tooltip';
import { Photo } from '../../shared/models/photo.model';
import { ThumbnailUrlPipe, ImageUrlPipe } from '../../shared/pipes/thumbnail-url.pipe';
import { TranslatePipe } from '../../shared/pipes/translate.pipe';
import { SyncedZoomComponent, ZoomState, FIT_ZOOM, isZoomed } from './synced-zoom.component';

export const COMPARE_THUMB_SIZE = 1920;
type ComparePhoto = Pick<Photo, 'path' | 'filename'>;

@Component({
  selector: 'app-compare-grid',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [NgTemplateOutlet, SyncedZoomComponent, ThumbnailUrlPipe, ImageUrlPipe],
  host: {
    class: 'flex-1 min-h-0 grid grid-cols-2 gap-1 overflow-hidden p-1',
    '[class.!grid-cols-1]': 'photos().length < 2',
    '[class.grid-rows-2]': 'photos().length > 2',
  },
  template: `
    @for (photo of photos(); track photo.path) {
      <div class="flex flex-col w-full h-full min-h-0 rounded overflow-hidden">
        <div class="relative flex-1 min-h-0 overflow-hidden">
          <app-synced-zoom #pane class="w-full h-full min-h-0"
                           [src]="photo.path | thumbnailUrl:thumbSize"
                           [fullResSrc]="photo.path | imageUrl:true"
                           [zoom]="zoom()" [groupLimit]="groupLimit()"
                           [focusPoint]="subjects()?.get(photo.path)?.center ?? null"
                           (zoomChange)="zoom.set($event)"
                           [loupeSrc]="photo.path | imageUrl:true"
                           [loupeActive]="loupeActive()"
                           [loupeZoom]="loupeZoom()"
                           [alt]="photo.filename" />
          <div class="absolute bottom-1 left-1 right-1 px-2 py-0.5 rounded bg-black/60 text-white text-xs truncate pointer-events-none"
               [class.mr-20]="!!overlay()">
            {{ photo.filename }}
          </div>
          <ng-container [ngTemplateOutlet]="overlay()" [ngTemplateOutletContext]="{ $implicit: photo, pane }" />
        </div>
        <ng-container [ngTemplateOutlet]="footer()" [ngTemplateOutletContext]="{ $implicit: photo }" />
      </div>
    }
  `,
})
export class CompareGridComponent {
  private readonly panes = viewChildren(SyncedZoomComponent);
  toggleZoom(path?: string): void {
    const index = this.photos().findIndex(photo => photo.path === path);
    this.panes()[Math.max(0, index)]?.toggleZoom();
  }

  protected readonly groupLimit = computed(() => {
    const limits = this.panes().map(pane => pane.nativeScale());
    return limits.some(limit => limit === null) ? null : Math.max(1, ...limits.map(limit => limit ?? 1));
  });

  protected readonly thumbSize = COMPARE_THUMB_SIZE;
  readonly photos = input.required<readonly ComparePhoto[]>();
  readonly zoom = model.required<ZoomState>();
  readonly subjects = input<ReadonlyMap<string, { center: [number, number] | null }>>();
  readonly loupeActive = input(false);
  readonly loupeZoom = input(3);
  readonly overlay = input<TemplateRef<{ $implicit: ComparePhoto; pane: SyncedZoomComponent }> | null>(null);
  readonly footer = input<TemplateRef<{ $implicit: ComparePhoto }> | null>(null);
}

@Component({
  selector: 'app-compare-reset',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [MatIconModule, MatButtonModule, MatTooltipModule, TranslatePipe],
  host: { class: 'contents' },
  template: `
    @if (zoomed()) {
      <button mat-icon-button class="!text-white"
              [matTooltip]="'gallery.compare.reset_zoom' | translate"
              [attr.aria-label]="'gallery.compare.reset_zoom' | translate"
              (click)="resetZoom()">
        <mat-icon>zoom_out_map</mat-icon>
      </button>
    }
  `,
})
export class CompareResetComponent {
  readonly zoom = model.required<ZoomState>();
  protected readonly zoomed = computed(() => isZoomed(this.zoom()));

  protected resetZoom(): void {
    this.zoom.set({ ...FIT_ZOOM });
  }
}
