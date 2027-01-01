import { ChangeDetectionStrategy, Component, computed, inject, signal, viewChild } from '@angular/core';
import { MAT_DIALOG_DATA, MatDialogRef, MatDialogModule } from '@angular/material/dialog';
import { MatIconModule } from '@angular/material/icon';
import { MatButtonModule } from '@angular/material/button';
import { MatTooltipModule } from '@angular/material/tooltip';
import { isTypingContext } from '../../shared/utils/keyboard';
import { Photo } from '../../shared/models/photo.model';
import { CompareGridComponent, CompareResetComponent } from './compare-grid.component';
import { TranslatePipe } from '../../shared/pipes/translate.pipe';
import { ZoomState, FIT_ZOOM, MAX_COMPARE_PANES } from './synced-zoom.component';

export interface CompareSelectedData {
  photos: Photo[];
}

/** Compare a hand-picked gallery selection. */
@Component({
  selector: 'app-compare-selected-dialog',
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [
    MatDialogModule, MatIconModule, MatButtonModule, MatTooltipModule,
    CompareGridComponent, CompareResetComponent, TranslatePipe,
  ],
  template: `
    <div class="flex flex-col h-full bg-black">
      <div class="flex items-center gap-2 px-3 py-2 text-white/90 text-sm shrink-0">
        <mat-icon class="!text-base !w-5 !h-5 !leading-5">compare</mat-icon>
        <span class="flex-1 truncate">{{ 'gallery.compare.title' | translate:{ count: panes().length } }}</span>
        <app-compare-reset [(zoom)]="zoom" />
        <button mat-icon-button class="!text-white"
                [matTooltip]="'dialog.close' | translate"
                [attr.aria-label]="'dialog.close' | translate"
                (click)="close()">
          <mat-icon>close</mat-icon>
        </button>
      </div>

      <app-compare-grid [photos]="panes()" [(zoom)]="zoom" />

      <div class="px-3 py-2 text-center text-white/60 text-xs shrink-0">
        {{ 'gallery.compare.hint' | translate }}
      </div>
    </div>
  `,
  host: { class: 'block h-full', '(document:keydown.z)': 'onZoomToggle($event)' },
})
export class CompareSelectedDialogComponent {
  private readonly dialogRef = inject(MatDialogRef<CompareSelectedDialogComponent>);
  private readonly data = inject<CompareSelectedData>(MAT_DIALOG_DATA);

  /** Pan/zoom shared by every pane, so a gesture on one moves them all in lockstep. */
  protected readonly zoom = signal<ZoomState>({ ...FIT_ZOOM });

  /** Extra selected photos are dropped rather than shrunk past usefulness. */
  protected readonly panes = computed(() => (this.data.photos ?? []).slice(0, MAX_COMPARE_PANES));

  private readonly grid = viewChild(CompareGridComponent);

  protected onZoomToggle(event: Event): void {
    if ((event instanceof KeyboardEvent && event.repeat) || isTypingContext(event)) return;
    event.preventDefault();
    this.grid()?.toggleZoom();
  }

  protected close(): void {
    this.dialogRef.close();
  }
}
