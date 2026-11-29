
import { Waves, ScanSearch } from "lucide-react";

function Header() {
  return (
    <header className="app-header">
      <div className="header-logo">
        <div className="logo-icon">
          <Waves size={24} />
        </div>

        <div>
          <h1>TrashCan AI</h1>
          <p>Underwater Waste Detection</p>
        </div>
      </div>

      <div className="header-status">
        <span className="status-dot"></span>
        <span>AI Detection System</span>
      </div>
    </header>
  );
}

export default Header;
