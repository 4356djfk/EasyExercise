import styles from './Toolbar.module.css';

export default function Toolbar({ onReset }) {
  return (
    <div className={styles.toolbar}>
      <div className={styles.brand}>
        <span className={styles.brandIcon}>🏋️</span>
        <span className={styles.brandName}>智能健身教练</span>
      </div>

      <nav className={styles.nav}>
        <button className={`${styles.navItem} ${styles.navItemActive}`}>
          <svg className={styles.navIcon} width="18" height="18" viewBox="0 0 24 24" fill="none"
               stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
          </svg>
          <span>当前对话</span>
        </button>
      </nav>

      <div className={styles.historySection}>
        <div className={styles.historyLabel}>历史记录</div>
        <div className={styles.historyList}>
          <div className={styles.historyItem} style={{ color: 'var(--text-muted)' }}>
            暂无历史记录
          </div>
        </div>
      </div>

      <div className={styles.footer}>
        <button className={styles.resetBtn} onClick={onReset}>重新开始</button>
        <span className={styles.version}>v0.2.0</span>
      </div>
    </div>
  );
}
