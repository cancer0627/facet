import { Component, Pipe, PipeTransform, inject, signal, computed, effect, untracked, OnInit, OnDestroy } from '@angular/core';
import { DecimalPipe, PercentPipe } from '@angular/common';
import { MatDialogModule, MAT_DIALOG_DATA } from '@angular/material/dialog';
import { MatButtonModule } from '@angular/material/button';
import { MatIconModule } from '@angular/material/icon';
import { MatProgressSpinnerModule } from '@angular/material/progress-spinner';
import { MatSnackBar } from '@angular/material/snack-bar';
import { firstValueFrom, timeout } from 'rxjs';
import { ApiService } from '../../core/services/api.service';
import type { components } from '../../core/api/schema';
import { AuthService } from '../../core/services/auth.service';
import { I18nService } from '../../core/services/i18n.service';
import { TranslatePipe } from '../../shared/pipes/translate.pipe';
import { ThumbnailUrlPipe } from '../../shared/pipes/thumbnail-url.pipe';
import { I18N, I18N_KEYS } from '../../core/i18n/keys';

interface FaceMarker {
  bbox: number[] | null;
  eyes: number[][];
  eyes_open_score: number | null;
  is_blink: boolean;
}

interface CritiqueBreakdown {
  metric: string;
  metric_key: string;
  value: number;
  weight: number;
  contribution: number;
}

interface CritiqueMetricRef {
  metric_key: string;
  value: number;
}

interface CategoryReasonDetail {
  key: string;
  value?: number;
  threshold?: number;
  tags?: string[];
}

interface CategoryMismatch {
  key: string;
  required?: unknown;
  actual?: unknown;
}

interface RejectedCategory {
  category: string;
  mismatch: CategoryMismatch;
}

interface CategoryReason {
  reason_key: string;
  category: string;
  details: CategoryReasonDetail[];
  rejected?: RejectedCategory[];
}

interface SkinTonePenalty {
  cast: string;
  delta: number;
}

interface CritiqueResponse {
  edit_plan?: components['schemas']['EditPlan'] | null;
  category: string;
  category_reason: CategoryReason;
  aggregate: number;
  breakdown: CritiqueBreakdown[];
  strengths: CritiqueMetricRef[];
  weaknesses: CritiqueMetricRef[];
  suggestions: string[];
  penalties: Record<string, number | boolean | SkinTonePenalty>;
  distortions?: string[];
  vlm_critique?: string;
  vlm_source?: string;
  vlm_available?: boolean;
  caption?: string;
}

interface PersonalizedSuggestion {
  action: string;
  reason: string;
}

interface PersonalizedSuggestionsResponse {
  available: boolean;
  source: 'cached' | 'generated' | 'unavailable';
  aggregate_score: number | null;
  vcg_submission_score: number | null;
  aggregate_suggestions: PersonalizedSuggestion[];
  vcg_suggestions: PersonalizedSuggestion[];
  generated_at: string | null;
  reason: string | null;
  warning: string | null;
}

// The CPU VLM（视觉语言模型）can take about a minute for one image, but a
// stuck backend must not leave the dialog in an endless loading state.
const PERSONALIZED_REQUEST_TIMEOUT_MS = 120_000;

@Pipe({ name: 'contributionColor', standalone: true })
export class ContributionColorPipe implements PipeTransform {
  transform(value: number, weight: number): string {
    const score = weight > 0 ? value / weight : 0;
    if (score >= 7.5) return 'text-green-400';
    if (score < 5.0) return 'text-red-400';
    return 'text-[var(--mat-sys-primary)]';
  }
}

@Pipe({ name: 'categoryReason', standalone: true })
export class CategoryReasonPipe implements PipeTransform {
  private i18n = inject(I18nService);

  transform(reason: CategoryReason): string {
    if (reason.reason_key === 'default') {
      return this.i18n.t(I18N.critique.reason.default);
    }
    if (reason.details.length === 0) {
      return this.i18n.t(I18N.critique.reason.matched_generic);
    }
    const details = reason.details.map(d => {
      if (d.key === 'tags') {
        return this.i18n.t(I18N.critique.reason.tags, { tags: d.tags!.join(', ') });
      }
      return this.i18n.t(`critique.reason.${d.key}`, {
        value: d.value ?? '',
        threshold: d.threshold ?? '',
      });
    });
    return `${this.i18n.t(I18N.critique.reason.classified_as, { category: reason.category })}: ${details.join('; ')}`;
  }
}

@Pipe({ name: 'mismatchReason', standalone: true })
export class MismatchReasonPipe implements PipeTransform {
  private i18n = inject(I18nService);

  transform(mismatch: CategoryMismatch): string {
    const key = mismatch.key;

    if (key === 'required_tags') {
      const tags = (mismatch.required as string[] || []).slice(0, 3).join(', ');
      const suffix = (mismatch.required as string[] || []).length > 3 ? ', …' : '';
      return this.i18n.t(I18N.critique.reason.mismatch.required_tags, { tags: tags + suffix });
    }
    if (key === 'excluded_tags') {
      return this.i18n.t(I18N.critique.reason.mismatch.excluded_tags, { tags: (mismatch.actual as string[]).join(', ') });
    }

    // Boolean filters — pick the right key based on required value
    if (['has_face', 'is_monochrome', 'is_silhouette', 'is_group_portrait'].includes(key)) {
      const suffix = mismatch.required ? '' : '_false';
      return this.i18n.t(`critique.reason.mismatch.${key}${suffix}`);
    }

    // Numeric filters
    if (mismatch.actual === null || mismatch.actual === undefined) {
      return this.i18n.t(I18N.critique.reason.mismatch.no_value);
    }
    return this.i18n.t(`critique.reason.mismatch.${key}`, {
      required: String(mismatch.required ?? ''),
      actual: String(mismatch.actual ?? ''),
    });
  }
}

/**
 * Distortion ids come from a config-replaceable server vocabulary, so an
 * unknown id has no ``critique.distortion.<id>`` bundle entry. When the
 * translation resolves to the key unchanged, fall back to a humanized form of
 * the id (underscores → spaces) rather than rendering the raw dotted key.
 */
@Pipe({ name: 'distortionLabel', standalone: true, pure: false })
export class DistortionLabelPipe implements PipeTransform {
  private i18n = inject(I18nService);

  transform(id: string): string {
    const key = `critique.distortion.${id}`;
    const label = this.i18n.t(key);
    return label === key ? id.replace(/_/g, ' ') : label;
  }
}

@Component({
  selector: 'app-photo-critique-dialog',
  standalone: true,
  imports: [
    MatDialogModule, MatButtonModule, MatIconModule, MatProgressSpinnerModule,
    DecimalPipe, PercentPipe, TranslatePipe, ThumbnailUrlPipe, ContributionColorPipe, CategoryReasonPipe, MismatchReasonPipe, DistortionLabelPipe,
  ],
  template: `
    <h2 mat-dialog-title class="!flex items-center gap-2 truncate">
      <mat-icon>analytics</mat-icon>
      <span class="flex-1">{{ I18N.critique.title | translate }}</span>
      <button mat-icon-button mat-dialog-close class="shrink-0 !-mt-1 !-mr-2" [attr.aria-label]="I18N.critique.close | translate">
        <mat-icon>close</mat-icon>
      </button>
    </h2>
    <mat-dialog-content class="!max-h-[70vh]">
      @if (loading()) {
        <div class="flex items-center justify-center py-8">
          <mat-spinner diameter="32" [attr.aria-label]="I18N.ui.labels.loading | translate" />
        </div>
      } @else if (error(); as e) {
        <div class="flex flex-col items-center gap-2 py-8 text-red-400">
          <mat-icon class="!text-4xl !w-10 !h-10">error_outline</mat-icon>
          <p class="text-sm">{{ e }}</p>
        </div>
      } @else if (critique(); as c) {
        <!-- Visual "why this score" overlay -->
        @if (overlaySupported()) {
          <div class="relative mb-4 rounded-lg overflow-hidden bg-black/20">
            <img [src]="data.photoPath | thumbnailUrl:1280" class="block w-full" alt="" />
            @if (overlayOn()) {
              <img [src]="overlayUrl()" (error)="onOverlayError()" class="absolute inset-0 w-full h-full opacity-60 mix-blend-multiply" alt="" />
              <svg class="absolute inset-0 w-full h-full" viewBox="0 0 1 1" preserveAspectRatio="none">
                @for (f of faceMarkers(); track $index) {
                  @if (f.bbox; as b) {
                    <rect [attr.x]="b[0]" [attr.y]="b[1]" [attr.width]="b[2] - b[0]" [attr.height]="b[3] - b[1]"
                          fill="none" [attr.stroke]="f.is_blink ? '#fbbf24' : '#22c55e'" stroke-width="0.005" />
                  }
                  @for (e of f.eyes; track $index) {
                    <circle [attr.cx]="e[0]" [attr.cy]="e[1]" r="0.006" [attr.fill]="f.is_blink ? '#fbbf24' : '#22c55e'" />
                  }
                }
              </svg>
            }
            <button mat-stroked-button class="!absolute !top-2 !right-2 !bg-[var(--mat-sys-surface)]/80" (click)="toggleOverlay()">
              <mat-icon>{{ overlayOn() ? 'visibility_off' : 'visibility' }}</mat-icon>
              {{ (overlayOn() ? I18N.critique.overlay_hide : I18N.critique.overlay_show) | translate }}
            </button>
          </div>
        }

        <!-- Category reason -->
        <div class="text-sm mb-4 p-3 rounded-lg bg-[var(--mat-sys-surface-container)]">
          <div class="text-xs uppercase tracking-wider opacity-50 mb-1">{{ I18N.critique.category_reason | translate }}</div>
          <div>{{ c.category_reason | categoryReason }}</div>
          @if (c.category_reason.rejected?.length) {
            <button class="mt-2 text-xs opacity-50 hover:opacity-80 flex items-center gap-1 cursor-pointer"
                    (click)="showRejected.set(!showRejected())">
              <mat-icon class="!text-sm !w-4 !h-4 !leading-4">{{ showRejected() ? 'expand_less' : 'expand_more' }}</mat-icon>
              {{ I18N.critique.reason.rejected_header | translate:{ count: '' + c.category_reason.rejected!.length } }}
            </button>
            @if (showRejected()) {
              <ul class="mt-1 space-y-0.5 text-xs">
                @for (r of c.category_reason.rejected; track r.category) {
                  <li class="flex items-center gap-1.5 opacity-70">
                    <mat-icon class="!text-xs !w-3.5 !h-3.5 !leading-3.5 text-red-400/60 shrink-0">close</mat-icon>
                    <span class="font-medium">{{ r.category }}</span>
                    <span class="opacity-60">— {{ r.mismatch | mismatchReason }}</span>
                  </li>
                }
              </ul>
            }
          }
        </div>

        <!-- Score breakdown table -->
        <div class="text-xs uppercase tracking-wider opacity-50 mb-2">{{ I18N.critique.breakdown | translate }}</div>
        <table class="w-full text-sm mb-4">
          <tbody>
            @for (item of c.breakdown; track item.metric_key) {
              <tr class="border-b border-[var(--mat-sys-outline-variant)]/30">
                <td class="py-1">{{ 'critique.metrics.' + item.metric_key | translate }}</td>
                <td class="text-right py-1" [class]="item.value | contributionColor:1">{{ item.value }}</td>
                <td class="text-right py-1 opacity-60">{{ item.weight | percent:'1.0-0' }}</td>
                <td class="text-right py-1 font-medium" [class]="item.contribution | contributionColor:item.weight">{{ item.contribution | number:'1.2-2' }}</td>
              </tr>
            }
          </tbody>
        </table>

        <!-- Strengths & Weaknesses side by side -->
        @if (c.strengths.length || c.weaknesses.length) {
          <div class="grid grid-cols-2 gap-4 mb-3">
            <div>
              @if (c.strengths.length) {
                <div class="text-xs uppercase tracking-wider text-green-400 mb-1">{{ I18N.critique.strengths | translate }}</div>
                <ul class="text-sm space-y-0.5">
                  @for (s of c.strengths; track s.metric_key) {
                    <li class="flex items-center gap-1.5">
                      <mat-icon class="!text-sm !w-4 !h-4 !leading-4 text-green-400 shrink-0">check_circle</mat-icon>
                      {{ 'critique.metrics.' + s.metric_key | translate }} ({{ s.value }})
                    </li>
                  }
                </ul>
              }
            </div>
            <div>
              @if (c.weaknesses.length) {
                <div class="text-xs uppercase tracking-wider text-red-400 mb-1">{{ I18N.critique.weaknesses | translate }}</div>
                <ul class="text-sm space-y-0.5">
                  @for (w of c.weaknesses; track w.metric_key) {
                    <li class="flex items-center gap-1.5">
                      <mat-icon class="!text-sm !w-4 !h-4 !leading-4 text-red-400 shrink-0">warning</mat-icon>
                      {{ 'critique.metrics.' + w.metric_key | translate }} ({{ w.value }})
                    </li>
                  }
                </ul>
              }
            </div>
          </div>
        }

        <!-- Detected distortions (advisory, zero-shot) -->
        @if (c.distortions?.length) {
          <div class="mb-3">
            <div class="text-xs uppercase tracking-wider text-amber-400 mb-1">{{ I18N.critique.distortions | translate }}</div>
            <div class="flex flex-wrap gap-1.5">
              @for (d of c.distortions; track d) {
                <span class="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs bg-amber-400/10 text-amber-400">
                  <mat-icon class="!text-xs !w-3.5 !h-3.5 !leading-3.5">warning_amber</mat-icon>
                  {{ d | distortionLabel }}
                </span>
              }
            </div>
          </div>
        }

        @if (c.edit_plan; as plan) {
          @if (plan.potential || plan.adjustments.length || plan.warnings.length) {
            <section class="mb-3 text-sm">
              <h3 class="font-medium mb-1">{{ I18N.critique.edit_plan.title | translate }}</h3>
              @if (plan.potential; as potential) {
                <p class="mb-1">
                  <strong>{{ I18N.sort_options.potential_score | translate }} {{ potential.score | number:'1.2-2' }}</strong>
                  · {{ I18N.critique.edit_plan[potential.level] | translate }}
                </p>
                <p class="mb-2">{{ I18N.critique.edit_plan[potential.focus] | translate }}</p>
              }
              @for (item of plan.adjustments; track item.control) {
                <div class="flex justify-between gap-3">
                  <span>{{ I18N.critique.edit_plan[item.reason] | translate }}</span>
                  <strong class="tabular-nums whitespace-nowrap">
                    {{ item.value > 0 ? '+' : '' }}{{ item.value | number:'1.0-2' }}{{ item.unit === 'EV' ? ' EV' : '' }}
                  </strong>
                </div>
              }
              @for (warning of plan.warnings; track warning) {
                <p class="text-amber-400">{{ I18N.critique.edit_plan[warning] | translate }}</p>
              }
              @if (plan.adjustments.length) {
                <p class="text-xs opacity-70">{{ I18N.critique.edit_plan.note | translate }}</p>
              }
            </section>
          }
        }

        <!-- Suggestions -->
        @if (c.suggestions.length) {
          <div class="mb-3">
            <div class="text-xs uppercase tracking-wider opacity-50 mb-1">{{ I18N.critique.suggestions | translate }}</div>
            <ul class="text-sm space-y-0.5">
              @for (tip of c.suggestions; track tip) {
                <li class="flex items-center gap-1.5">
                  <mat-icon class="!text-sm !w-4 !h-4 !leading-4 text-blue-400 shrink-0">lightbulb</mat-icon>
                  <span>
                    @if (suggestionDetail(c, tip); as detail) {
                      <span class="font-medium">{{ 'critique.metrics.' + tip | translate }} {{ detail.value | number:'1.1-1' }} · {{ detail.weight | percent:'1.0-0' }}</span>
                      <span class="opacity-60"> — </span>
                    }
                    {{ 'critique.suggestion.' + tip | translate }}
                  </span>
                </li>
              }
            </ul>
          </div>
        }

        <!-- Penalties -->
        @if (hasPenalties()) {
          <div class="mt-3 text-xs opacity-60">
            <span class="uppercase tracking-wider">{{ I18N.critique.penalties | translate }}:</span>
            @if (c.penalties['blink']) { <span class="ml-2 text-red-400">{{ I18N.critique.penalty.blink | translate }}</span> }
            @if (c.penalties['noise']) { <span class="ml-2">{{ I18N.critique.penalty.noise | translate:{ value: '' + c.penalties['noise'] } }}</span> }
            @if (c.penalties['highlight_clipping']) { <span class="ml-2">{{ I18N.critique.penalty.highlight_clipping | translate:{ value: '' + c.penalties['highlight_clipping'] } }}</span> }
            @if (c.penalties['shadow_clipping']) { <span class="ml-2">{{ I18N.critique.penalty.shadow_clipping | translate:{ value: '' + c.penalties['shadow_clipping'] } }}</span> }
            @if (skinTone(); as st) { <span class="ml-2 text-amber-400">{{ I18N.critique.penalty.skin_tone | translate:{ cast: ('critique.skin_cast.' + st.cast | translate), delta: '' + st.delta } }}</span> }
          </div>
        }

        <!-- Personalized Suggestions -->
        <div class="mt-4 mb-3 p-3 rounded-lg bg-[var(--mat-sys-surface-container)]">
          <div class="flex items-center mb-2">
            <div class="flex-1 text-xs uppercase tracking-wider opacity-50">{{ I18N.critique.personalized_title | translate }}</div>
            <button mat-icon-button class="!w-6 !h-6 !p-0 opacity-60 hover:opacity-90"
                    [disabled]="personalizedLoading() || personalizedRefreshing()"
                    [attr.aria-label]="I18N.critique.personalized_refresh | translate"
                    [title]="I18N.critique.personalized_refresh | translate"
                    (click)="refreshPersonalized()">
              @if (personalizedLoading() || personalizedRefreshing()) {
                <mat-spinner diameter="16" [attr.aria-label]="I18N.ui.labels.loading | translate" />
              } @else {
                <mat-icon class="!text-base !w-4 !h-4 !leading-4">refresh</mat-icon>
              }
            </button>
          </div>

          @if (personalizedLoading()) {
            <div class="flex items-center gap-2 text-sm opacity-70">
              <mat-spinner diameter="18" [attr.aria-label]="I18N.ui.labels.loading | translate" />
              <span>{{ I18N.critique.personalized_loading | translate }}</span>
            </div>
          } @else if (personalizedError(); as personalizedError) {
            <p class="text-sm text-amber-400">{{ personalizedError }}</p>
          } @else if (personalizedSuggestions(); as p) {
            @if (p.warning) {
              <p class="mb-2 text-xs text-amber-400">{{ personalizedMessageKey(p.warning) | translate }}</p>
            }
            @if (p.available) {
              <div class="flex flex-col gap-3">
                <div>
                  <div class="text-xs uppercase tracking-wider text-blue-400 mb-1">
                    {{ I18N.critique.personalized_aggregate | translate }}
                    @if (p.aggregate_score !== null) { · {{ p.aggregate_score | number:'1.1-1' }} }
                  </div>
                  <ul class="text-sm space-y-1">
                    @for (tip of p.aggregate_suggestions; track tip.action) {
                      <li class="flex items-start gap-1.5">
                        <mat-icon class="!text-sm !w-4 !h-4 !leading-4 text-blue-400 shrink-0 mt-0.5">lightbulb</mat-icon>
                        <span><span class="font-medium">{{ tip.action }}</span><span class="opacity-60"> — {{ tip.reason }}</span></span>
                      </li>
                    }
                  </ul>
                </div>
                <div>
                  <div class="text-xs uppercase tracking-wider text-purple-400 mb-1">
                    {{ I18N.critique.personalized_vcg | translate }}
                    @if (p.vcg_submission_score !== null) { · {{ p.vcg_submission_score | number:'1.2-2' }} }
                  </div>
                  <ul class="text-sm space-y-1">
                    @for (tip of p.vcg_suggestions; track tip.action) {
                      <li class="flex items-start gap-1.5">
                        <mat-icon class="!text-sm !w-4 !h-4 !leading-4 text-purple-400 shrink-0 mt-0.5">lightbulb</mat-icon>
                        <span><span class="font-medium">{{ tip.action }}</span><span class="opacity-60"> — {{ tip.reason }}</span></span>
                      </li>
                    }
                  </ul>
                </div>
              </div>
            } @else {
              <p class="text-sm text-amber-400">{{ personalizedMessageKey(p.reason) | translate }}</p>
            }
          }
        </div>

        <!-- VLM Critique -->
        @if (c.vlm_critique) {
          <div class="mt-4 p-3 rounded-lg bg-[var(--mat-sys-surface-container)]">
            <div class="flex items-center mb-1">
              <div class="flex-1 text-xs uppercase tracking-wider opacity-50">{{ I18N.critique.vlm_title | translate }}</div>
              @if (vlmRefreshing()) {
                <mat-spinner diameter="16" [attr.aria-label]="I18N.ui.labels.loading | translate" />
              } @else {
                <button mat-icon-button class="!w-6 !h-6 !p-0 opacity-50 hover:opacity-90"
                        [attr.aria-label]="I18N.critique.vlm_refresh | translate"
                        [title]="I18N.critique.vlm_refresh | translate"
                        (click)="refreshVlm()">
                  <mat-icon class="!text-base !w-4 !h-4 !leading-4">refresh</mat-icon>
                </button>
              }
            </div>
            <p class="text-sm whitespace-pre-line">{{ c.vlm_critique }}</p>
          </div>
        }
      }
    </mat-dialog-content>
  `,
})
export class PhotoCritiqueDialogComponent implements OnInit, OnDestroy {
  protected get I18N() { return I18N_KEYS; }
  private readonly api = inject(ApiService);
  private readonly auth = inject(AuthService);
  private readonly i18n = inject(I18nService);
  private readonly snack = inject(MatSnackBar);
  protected readonly data = inject<{ photoPath: string; vlmAvailable: boolean }>(MAT_DIALOG_DATA);

  protected readonly loading = signal(true);
  protected readonly critique = signal<CritiqueResponse | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly showRejected = signal(false);
  protected readonly overlayOn = signal(false);
  protected readonly faceMarkers = signal<FaceMarker[]>([]);
  protected readonly overlaySupported = computed(() => this.auth.hasFeature('show_saliency_overlay'));
  protected readonly overlayUrl = computed(
    () => `/api/saliency_overlay?path=${encodeURIComponent(this.data.photoPath)}`,
  );

  protected async toggleOverlay(): Promise<void> {
    const next = !this.overlayOn();
    this.overlayOn.set(next);
    if (next && this.faceMarkers().length === 0) {
      try {
        const res = await firstValueFrom(
          this.api.get<{ faces: FaceMarker[] }>('/photo/face_markers', { path: this.data.photoPath }),
        );
        this.faceMarkers.set(res.faces ?? []);
      } catch {
        // Face boxes are an optional embellishment; the heatmap still shows.
      }
    }
  }

  protected onOverlayError(): void {
    this.overlayOn.set(false);
    this.snack.open(this.i18n.t(I18N.critique.overlay_error), this.i18n.t(I18N.common.dismiss), { duration: 3000 });
  }
  protected readonly hasPenalties = computed(() => {
    const c = this.critique();
    return !!(c && Object.keys(c.penalties).length > 0);
  });

  protected readonly skinTone = computed<SkinTonePenalty | null>(() => {
    const p = this.critique()?.penalties['skin_tone'];
    return p && typeof p === 'object' ? p : null;
  });

  protected readonly vlmRefreshing = signal(false);
  protected readonly personalizedLoading = signal(true);
  protected readonly personalizedRefreshing = signal(false);
  protected readonly personalizedSuggestions = signal<PersonalizedSuggestionsResponse | null>(null);
  protected readonly personalizedError = signal<string | null>(null);

  protected suggestionDetail(critique: CritiqueResponse, metricKey: string): CritiqueBreakdown | undefined {
    return critique.breakdown.find(item => item.metric_key === metricKey);
  }

  protected personalizedMessageKey(code: string | null | undefined): string {
    switch (code) {
      case 'edition_required':
        return I18N.critique.personalized_edition_required;
      case 'vlm_unavailable':
        return I18N.critique.personalized_vlm_unavailable;
      case 'score_unavailable':
        return I18N.critique.personalized_score_unavailable;
      case 'refresh_failed':
        return I18N.critique.personalized_refresh_failed;
      default:
        return I18N.critique.personalized_unavailable;
    }
  }

  private activeLocale: string | null = null;
  private critiqueRequest = 0;
  private personalizedRequest = 0;

  constructor() {
    effect(() => {
      const lang = this.i18n.locale();
      untracked(() => {
        if (this.activeLocale !== null && this.activeLocale !== lang) {
          void this.ngOnInit();
        }
      });
    });
  }

  ngOnDestroy(): void {
    this.activeLocale = null;
    ++this.critiqueRequest;
    ++this.personalizedRequest;
  }

  async ngOnInit(): Promise<void> {
    this.activeLocale = this.i18n.locale();
    ++this.personalizedRequest;
    this.critique.set(null);
    this.personalizedSuggestions.set(null);
    this.personalizedLoading.set(true);
    this.personalizedError.set(null);
    this.error.set(null);
    this.loading.set(true);
    this.vlmRefreshing.set(false);
    if (this.data.vlmAvailable) {
      await this.loadCritique(false, true);
    } else {
      void this.loadPersonalizedSuggestions();
      await this.loadCritique();
    }
  }

  private async loadCritique(refresh = false, progressive = false): Promise<void> {
    const lang = this.i18n.locale();
    const request = ++this.critiqueRequest;
    const current = () => request === this.critiqueRequest && lang === this.i18n.locale();
    try {
      if (progressive) {
        const rules = await firstValueFrom(this.api.get<CritiqueResponse>('/critique', {
          path: this.data.photoPath, mode: 'rule', lang,
        }));
        if (!current()) return;
        this.critique.set(rules);
        this.loading.set(false);
        this.vlmRefreshing.set(true);
      }
      const mode = progressive ? 'combined' : refresh || this.data.vlmAvailable ? 'vlm' : 'rule';
      const params: Record<string, string> = { path: this.data.photoPath, mode, lang };
      if (refresh) params['refresh'] = 'true';
      const res = await firstValueFrom(this.api.get<CritiqueResponse>('/critique', params));
      if (current()) this.critique.set(res);
    } catch (err: unknown) {
      if (current() && !refresh && !this.critique()) {
        const message = err instanceof Error ? err.message : this.i18n.t(I18N.critique.error_fallback);
        this.error.set(message);
      }
    } finally {
      if (current()) {
        this.loading.set(false);
        this.vlmRefreshing.set(false);
        if (progressive) void this.loadPersonalizedSuggestions();
      }
    }
  }

  private async loadPersonalizedSuggestions(refresh = false): Promise<void> {
    if (refresh && (this.personalizedLoading() || this.personalizedRefreshing())) return;
    const lang = this.i18n.locale();
    const request = ++this.personalizedRequest;
    const current = () => request === this.personalizedRequest && lang === this.i18n.locale();
    this.personalizedRefreshing.set(refresh);
    this.personalizedLoading.set(!refresh);
    try {
      const res = await firstValueFrom(
        this.api.get<PersonalizedSuggestionsResponse>('/personalized_suggestions', {
          path: this.data.photoPath,
          lang,
          refresh: refresh ? 'true' : 'false',
        }).pipe(timeout(PERSONALIZED_REQUEST_TIMEOUT_MS)),
      );
      if (!current()) return;
      this.personalizedSuggestions.set(res);
      this.personalizedError.set(null);
    } catch {
      if (!current()) return;
      if (this.personalizedSuggestions()) {
        this.snack.open(
          this.i18n.t(I18N.critique.personalized_refresh_failed),
          this.i18n.t(I18N.common.dismiss),
          { duration: 3000 },
        );
      } else {
        this.personalizedError.set(this.i18n.t(I18N.critique.personalized_unavailable));
      }
    } finally {
      if (current()) {
        this.personalizedLoading.set(false);
        this.personalizedRefreshing.set(false);
      }
    }
  }

  protected refreshPersonalized(): void {
    void this.loadPersonalizedSuggestions(true);
  }

  protected async refreshVlm(): Promise<void> {
    if (this.vlmRefreshing()) return;
    this.vlmRefreshing.set(true);
    await this.loadCritique(true);
  }
}
