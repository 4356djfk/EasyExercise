import styles from './RiskBadge.module.css';

const LABELS = { safe: '安全', caution: '注意', high: '高风险' };

export default function RiskBadge({ level }) {
  return (
    <span className={`${styles.badge} ${styles[level]}`}>
      {LABELS[level] || level}
    </span>
  );
}
