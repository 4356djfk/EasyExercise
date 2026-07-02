import { useState } from 'react';
import RiskBadge from './RiskBadge';
import { getDisplayName } from '../utils/names';
import styles from './ExerciseItem.module.css';

export default function ExerciseItem({ exercise }) {
  const { name, sets, reps, notes, risk, replaced, replacement, images } = exercise;
  const displayName = getDisplayName(name);
  const replDisplayName = replacement ? getDisplayName(replacement) : null;
  const [expanded, setExpanded] = useState(false);
  const hasImages = images && images.length > 0;

  return (
    <div className={`${styles.card} ${styles[risk]} ${replaced ? styles.replaced : ''}`}>
      <div
        className={`${styles.header} ${hasImages ? styles.clickable : ''}`}
        onClick={() => hasImages && setExpanded(e => !e)}
      >
        <div className={styles.headerLeft}>
          <span className={`${styles.name} ${replaced ? styles.strikethrough : ''}`}>
            {displayName}
          </span>
          <span className={styles.engName}>{name}</span>
        </div>
        <div className={styles.headerRight}>
          <span className={styles.setsReps}>{sets} 组 × {reps}</span>
          <RiskBadge level={risk} />
          {hasImages && (
            <span className={`${styles.toggleBtn} ${expanded ? styles.toggleOpen : ''}`}>
              {expanded ? '▲' : '▼'}
            </span>
          )}
        </div>
      </div>

      {hasImages && (
        <div className={`${styles.imagesRow} ${expanded ? styles.imagesOpen : ''}`}>
          {images.map((src, i) => (
            <div key={i} className={styles.imageWrap}>
              <img className={styles.image} src={src} alt={`${displayName} ${i + 1}`} loading="lazy" />
            </div>
          ))}
        </div>
      )}

      {(notes || replDisplayName) && (
        <div className={styles.footer}>
          {notes && <span className={styles.notes}>{notes}</span>}
          {replDisplayName && (
            <span className={styles.replacement}>替代动作: {replDisplayName}</span>
          )}
        </div>
      )}
    </div>
  );
}
